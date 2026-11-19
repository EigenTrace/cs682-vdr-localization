"""Localization metrics: pointing accuracy and zone Dice/IoU (RQ1). Owner: Member D.

Zone overlap follows ViDoRe V3 (Sec. 3.3 / 4.3): each annotator's boxes are merged into one *zone*,
the prediction is compared to each annotator's zone by pixel overlap (IoU and F1 = Dice), and the
best-matching annotator counts ("a model should not be penalized for matching any valid
interpretation"). The V3 reference numbers are Dice 0.089 (Qwen3-VL-30B boxes), 0.065 (Gemini 3
Pro boxes) and 0.602 (agreement between two human annotators).

Our predicted zone is the top ``fraction`` of grid cells by heatmap value. ``fraction="oracle"``
uses as many cells as the annotator's zone covers, which measures how well the heatmap *ranks*
cells independently of the threshold.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from vdrloc.data.schema import EvidenceBox, Qrel
from vdrloc.localization.geometry import (
    boxes_to_pixel_mask,
    cell_center,
    cells_to_pixel_mask,
    peak_cell,
    top_fraction_cells,
)

DEFAULT_FRACTIONS: tuple[float | str, ...] = (0.05, 0.1, 0.2, "oracle")


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    denom = int(pred.sum()) + int(gt.sum())
    return 2.0 * int(np.logical_and(pred, gt).sum()) / denom if denom else 1.0


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = int(np.logical_or(pred, gt).sum())
    return int(np.logical_and(pred, gt).sum()) / union if union else 1.0


def pointing_hit(
    heat: torch.Tensor,
    boxes: Sequence[EvidenceBox],
    width: int,
    height: int,
    tolerance: float = 0.0,
) -> bool:
    """Pointing game (Zhang et al., ECCV 2016): does the centre of the hottest cell fall inside a box?

    ``tolerance`` grows every box by that many page pixels on each side.
    """
    r, c = peak_cell(heat)
    x, y = cell_center(r, c, heat.shape[0], heat.shape[1], width, height)
    return any(
        b.x1 - tolerance <= x <= b.x2 + tolerance and b.y1 - tolerance <= y <= b.y2 + tolerance
        for b in boxes
    )


def zone_scores(
    heat: torch.Tensor,
    qrel: Qrel,
    width: int,
    height: int,
    fraction: float | str,
    scale: float = 0.25,
) -> dict[str, float | int]:
    """Best-annotator Dice and IoU between the predicted zone and the human zones."""
    best = {"dice": float("nan"), "iou": float("nan"), "annotator": -1}
    by_annotator = qrel.boxes_by_annotator()
    for annotator, boxes in sorted(by_annotator.items()):
        gt = boxes_to_pixel_mask([b.clipped(width, height) for b in boxes], width, height, scale)
        if not gt.any():
            continue
        frac = float(gt.mean()) if fraction == "oracle" else float(fraction)
        pred = cells_to_pixel_mask(
            top_fraction_cells(heat, min(1.0, max(frac, 1e-9))), width, height, scale
        )
        d, j = dice(pred, gt), iou(pred, gt)
        if np.isnan(best["dice"]) or d > best["dice"]:
            best = {"dice": d, "iou": j, "annotator": annotator}
    return best


def localize_pair(
    heat: torch.Tensor,
    qrel: Qrel,
    width: int,
    height: int,
    fractions: Sequence[float | str] = DEFAULT_FRACTIONS,
    scale: float = 0.25,
) -> dict[str, float | int | bool]:
    """All localization metrics for one (query, relevant page) pair."""
    out: dict[str, float | int | bool] = {
        "pointing": pointing_hit(heat, qrel.boxes, width, height),
        "gt_area_fraction": float(
            boxes_to_pixel_mask(
                [b.clipped(width, height) for b in qrel.boxes], width, height, scale
            ).mean()
        ),
    }
    for f in fractions:
        tag = f if isinstance(f, str) else f"{f:g}"
        z = zone_scores(heat, qrel, width, height, f, scale)
        out[f"dice@{tag}"] = z["dice"]
        out[f"iou@{tag}"] = z["iou"]
    return out


def summarize(rows: Sequence[dict], keys: Sequence[str] | None = None) -> dict[str, float]:
    """Mean of each numeric metric over rows (NaNs skipped); booleans become rates."""
    if not rows:
        return {}
    skip = ("query_id", "corpus_id", "annotator", "score_grade")
    keys = keys or [
        k for k, v in rows[0].items() if isinstance(v, (int, float, bool)) and k not in skip
    ]
    out: dict[str, float] = {"n": float(len(rows))}
    for k in keys:
        vals = np.array([float(r[k]) for r in rows if k in r], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[k] = float(vals.mean()) if vals.size else float("nan")
    return out
