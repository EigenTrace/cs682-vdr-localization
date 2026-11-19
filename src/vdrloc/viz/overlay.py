"""Draw a heatmap and the human evidence boxes over a page. Owner: Member D.

These overlays are the main qualitative figure for RQ1 and the fastest way to check that the patch
grid is aligned with the page: on a correct run, hot cells sit on words of the query.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from vdrloc.data.schema import EvidenceBox  # noqa: E402

ANNOTATOR_COLORS = ("#1f77b4", "#2ca02c", "#9467bd")


def overlay_heatmap(
    image: Image.Image,
    heat: torch.Tensor,
    boxes: Sequence[EvidenceBox],
    out_path: str | Path,
    title: str | None = None,
    pred_box: tuple[float, float, float, float]
    | None = None,  # drawn dashed orange (e.g. a zoom crop)
    alpha: float = 0.55,
    max_side: int = 1100,
    min_heat: float = 0.15,
) -> Path:
    width, height = image.size
    scale = min(1.0, max_side / max(width, height))
    shown = image.convert("RGB").resize((round(width * scale), round(height * scale)))
    h = heat.detach().float().cpu().numpy()
    h = (h - h.min()) / (h.max() - h.min()) if h.max() > h.min() else np.zeros_like(h)
    h = np.ma.masked_less(h, min_heat)  # leave cold cells transparent so the page stays readable

    fig, ax = plt.subplots(figsize=(6, 6 * height / width), dpi=150)
    ax.imshow(shown)
    ax.imshow(
        h,
        cmap="turbo",
        alpha=alpha,
        vmin=0.0,
        vmax=1.0,
        extent=(0, shown.width, shown.height, 0),
        interpolation="nearest",
    )
    for b in boxes:
        color = ANNOTATOR_COLORS[b.annotator % len(ANNOTATOR_COLORS)]
        ax.add_patch(
            Rectangle(
                (b.x1 * scale, b.y1 * scale),
                b.width * scale,
                b.height * scale,
                fill=False,
                edgecolor=color,
                linewidth=2,
            )
        )
    if pred_box is not None:
        x1, y1, x2, y2 = (v * scale for v in pred_box)
        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="#ff7f0e",
                linewidth=2,
                linestyle="--",
            )
        )
    if title:
        ax.set_title(title, fontsize=8, wrap=True)
    ax.axis("off")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
