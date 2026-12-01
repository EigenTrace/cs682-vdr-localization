"""Qualitative figure for RQ3 (Member E): page + heatmap, the chosen crop, and the rank change.

One row per example: left, the page with the retriever's heatmap, the human evidence boxes and the
crop (dashed orange); right, the crop as the model re-encodes it. The row title gives the query and
the rank of the first relevant page before -> after zoom-in.
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from vdrloc.viz.overlay import ANNOTATOR_COLORS  # noqa: E402


def _draw_page(ax, image, heat, boxes, crop_box, alpha=0.5, min_heat=0.15, max_side=1100):
    width, height = image.size
    scale = min(1.0, max_side / max(width, height))
    shown = image.convert("RGB").resize((round(width * scale), round(height * scale)))
    ax.imshow(shown)
    if heat is not None:
        h = heat.detach().float().cpu().numpy() if hasattr(heat, "detach") else np.asarray(heat)
        h = (h - h.min()) / (h.max() - h.min()) if h.max() > h.min() else np.zeros_like(h)
        ax.imshow(
            np.ma.masked_less(h, min_heat),
            cmap="turbo",
            alpha=alpha,
            vmin=0.0,
            vmax=1.0,
            extent=(0, shown.width, shown.height, 0),
            interpolation="nearest",
        )
    for b in boxes:
        ax.add_patch(
            Rectangle(
                (b.x1 * scale, b.y1 * scale),
                b.width * scale,
                b.height * scale,
                fill=False,
                edgecolor=ANNOTATOR_COLORS[b.annotator % len(ANNOTATOR_COLORS)],
                linewidth=1.5,
            )
        )
    x1, y1, x2, y2 = (v * scale for v in crop_box)
    ax.add_patch(
        Rectangle(
            (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="#ff7f0e", lw=2.5, linestyle="--"
        )
    )
    ax.axis("off")


def draw_zoom_examples(examples: Sequence[dict[str, Any]], out_path: str | Path) -> Path:
    """``examples``: dicts with ``image``, ``heat`` (or None), ``boxes`` (EvidenceBox list),
    ``box`` (crop, page pixels), ``query``, ``rank_before``, ``rank_after``."""
    from vdrloc.rerank.zoom import crop_image

    n = len(examples)
    if n == 0:
        raise ValueError("no examples to draw")
    fig, axes = plt.subplots(
        n, 2, figsize=(9, 5.2 * n), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]}, squeeze=False
    )
    for row, ex in zip(axes, examples):
        _draw_page(row[0], ex["image"], ex.get("heat"), ex.get("boxes", []), ex["box"])
        row[1].imshow(crop_image(ex["image"].convert("RGB"), tuple(ex["box"])))
        row[1].axis("off")
        query = textwrap.fill(ex["query"], 90)
        row[0].set_title(
            f"{query}\nfirst relevant page: rank {ex['rank_before']} → {ex['rank_after']}",
            fontsize=8,
            loc="left",
        )
        row[1].set_title("crop re-encoded by the retriever", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def zoom_figure(
    corpus, cfg: dict[str, Any], system: str, n: int = 3, out_path: str | Path | None = None
) -> tuple[Path, list[dict]]:
    """Pick the ``n`` most improved queries of a saved zoom run and draw them. Heatmaps come from
    ``cfg``'s retriever (cached page embeddings; only the queries are encoded)."""
    from vdrloc.localization.attribution import patch_attribution
    from vdrloc.paths import figures_dir
    from vdrloc.rerank.analysis import load_zoom_run, pick_examples
    from vdrloc.retrieval.factory import build_retriever

    picks = pick_examples(corpus, system, n)
    if not picks:
        raise ValueError(f"{system}: no query where zoom-in moved the first relevant page up")
    method = load_zoom_run(corpus.name, system)["zoom"].get("method", "argmax")
    retriever = build_retriever(cfg, corpus.name)
    retriever.index(corpus, page_ids=sorted({p["corpus_id"] for p in picks}))
    q_embs = retriever.query_embeddings([corpus.queries[p["query_id"]] for p in picks])
    examples = []
    for p in picks:
        page = retriever.page_embedding(p["corpus_id"])
        qrel = corpus.qrel(p["query_id"], p["corpus_id"])
        examples.append(
            {
                **p,
                "image": corpus.image(p["corpus_id"]),
                "heat": patch_attribution(q_embs[p["query_id"]], page, method).heatmap,
                "boxes": list(qrel.boxes) if qrel else [],
                "query": corpus.queries[p["query_id"]].text,
            }
        )
    out = out_path or figures_dir() / corpus.name / system / "zoom_examples.png"
    return draw_zoom_examples(examples, out), picks
