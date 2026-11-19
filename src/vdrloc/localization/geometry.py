"""Page geometry: patch-grid cells <-> page pixels, and rasterized masks. Owner: Member D.

Convention everywhere: the grid has ``ny`` rows and ``nx`` columns covering the *whole* page, and
cell ``(r, c)`` spans ``x in [c*W/nx, (c+1)*W/nx)`` and ``y in [r*H/ny, (r+1)*H/ny)`` in original
page pixels (``W, H = page width, height``). This holds for ColPali, ColQwen2.5 and ColSmol because
all three resize the full page onto their grid (see ``vdrloc/retrieval/colpali.py``).

Overlap metrics are computed on masks rasterized at ``scale`` x the page size (default 0.25, i.e.
about 425x550 for a 1700x2200 page), which is plenty for boxes tens of pixels tall.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from vdrloc.data.schema import EvidenceBox

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in page pixels


def cell_box(row: int, col: int, ny: int, nx: int, width: int, height: int) -> Box:
    return (col * width / nx, row * height / ny, (col + 1) * width / nx, (row + 1) * height / ny)


def cell_center(
    row: int, col: int, ny: int, nx: int, width: int, height: int
) -> tuple[float, float]:
    x1, y1, x2, y2 = cell_box(row, col, ny, nx, width, height)
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def top_fraction_cells(heat: torch.Tensor, fraction: float) -> torch.Tensor:
    """Boolean ``(ny, nx)`` mask of the top ``ceil(fraction * cells)`` cells (at least one)."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    flat = heat.flatten()
    k = max(1, math.ceil(fraction * flat.numel()))
    order = torch.argsort(flat, descending=True, stable=True)[:k]
    mask = torch.zeros_like(flat, dtype=torch.bool)
    mask[order] = True
    return mask.view_as(heat)


def peak_cell(heat: torch.Tensor) -> tuple[int, int]:
    idx = int(torch.argmax(heat))
    return divmod(idx, heat.shape[1])


def smooth(heat: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """Binomial blur (``kernel`` x ``kernel`` cells, odd), zero-padded at the page border.

    Turns scattered hot cells into regions while keeping a lone hot cell as the peak. Zero padding
    (rather than averaging only in-page cells) avoids inflating cells on the page border.
    """
    if kernel <= 1:
        return heat
    if kernel % 2 == 0:
        raise ValueError("kernel must be odd")
    row = torch.tensor([math.comb(kernel - 1, i) for i in range(kernel)], dtype=torch.float32)
    k2 = torch.outer(row, row)
    k2 = (k2 / k2.sum())[None, None]
    return F.conv2d(heat.float()[None, None], k2, padding=kernel // 2)[0, 0]


def peak_window(
    heat: torch.Tensor, width: int, height: int, area_fraction: float, kernel: int = 3
) -> Box:
    """A window covering ``area_fraction`` of the page (same aspect ratio as the page), centred on
    the peak of the smoothed heatmap and shifted to stay inside the page.

    Argmax heatmaps are sparse (each query token lights up one cell), so the bounding box of the top
    cells often spans the whole page; a window around the densest spot is a usable crop.
    """
    r, c = peak_cell(smooth(heat, kernel))
    cx, cy = cell_center(r, c, heat.shape[0], heat.shape[1], width, height)
    side = math.sqrt(max(min(area_fraction, 1.0), 1e-6))
    w, h = side * width, side * height
    x1 = min(max(cx - w / 2, 0.0), width - w)
    y1 = min(max(cy - h / 2, 0.0), height - h)
    return (x1, y1, x1 + w, y1 + h)


def cells_to_box(cell_mask: torch.Tensor, width: int, height: int, pad: float = 0.0) -> Box:
    """Bounding box (page pixels) of the selected cells, grown by ``pad`` x page size on each side."""
    rows, cols = torch.nonzero(cell_mask, as_tuple=True)
    if rows.numel() == 0:
        return (0.0, 0.0, float(width), float(height))
    ny, nx = cell_mask.shape
    x1 = int(cols.min()) * width / nx - pad * width
    y1 = int(rows.min()) * height / ny - pad * height
    x2 = (int(cols.max()) + 1) * width / nx + pad * width
    y2 = (int(rows.max()) + 1) * height / ny + pad * height
    return (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))


def raster_shape(width: int, height: int, scale: float) -> tuple[int, int]:
    return (max(1, round(height * scale)), max(1, round(width * scale)))


def cells_to_pixel_mask(
    cell_mask: torch.Tensor, width: int, height: int, scale: float = 0.25
) -> np.ndarray:
    """Upsample a ``(ny, nx)`` cell mask to a ``(H*scale, W*scale)`` pixel mask (nearest cell)."""
    hs, ws = raster_shape(width, height, scale)
    ny, nx = cell_mask.shape
    rows = np.minimum((np.arange(hs) + 0.5) * ny / hs, ny - 1).astype(int)
    cols = np.minimum((np.arange(ws) + 0.5) * nx / ws, nx - 1).astype(int)
    return cell_mask.cpu().numpy()[np.ix_(rows, cols)]


def boxes_to_pixel_mask(
    boxes: Iterable[EvidenceBox | Box], width: int, height: int, scale: float = 0.25
) -> np.ndarray:
    """Union of rectangles as a ``(H*scale, W*scale)`` boolean mask."""
    hs, ws = raster_shape(width, height, scale)
    mask = np.zeros((hs, ws), dtype=bool)
    for b in boxes:
        x1, y1, x2, y2 = (b.x1, b.y1, b.x2, b.y2) if isinstance(b, EvidenceBox) else b
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        c1, c2 = int(math.floor(x1 * ws / width)), int(math.ceil(x2 * ws / width))
        r1, r2 = int(math.floor(y1 * hs / height)), int(math.ceil(y2 * hs / height))
        mask[max(0, r1) : min(hs, r2), max(0, c1) : min(ws, c2)] = True
    return mask
