"""Sanity checks on the human evidence boxes. Owner: Member A.

Before trusting RQ1 numbers we check that the labels are what we think they are: every box lies on
its page, corners are ordered, and the evidence covers a plausible share of the page. The share
matters for reading Dice: our predicted zones cover 5 / 10 / 20 % of the page, so evidence that
usually covers ~10 % makes the 10 % zone the fair comparison (the "oracle" setting uses the true
share per page).

``vdrloc audit-boxes`` prints one row per corpus, writes ``results/summary/box_audit.csv`` and,
with ``--figures N``, draws N random (query, page) pairs for checking by eye.
"""

from __future__ import annotations

import random
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import Qrel
from vdrloc.localization.geometry import boxes_to_pixel_mask

TOLERANCE_PX = 2  # boxes may overshoot the page edge by a pixel or two after rounding


def page_size(corpus: CorpusData, corpus_id: int) -> tuple[int, int]:
    """Width and height from the image header (no full decode)."""
    if corpus.image_loader is None:
        raise RuntimeError("box audit needs page images (load the corpus with_images=True)")
    return corpus.image_loader(corpus_id).size


def audit_pair(qrel: Qrel, width: int, height: int) -> dict[str, Any]:
    boxes = qrel.boxes
    annotators = sorted({b.annotator for b in boxes})
    per_annotator = [
        float(boxes_to_pixel_mask([b for b in boxes if b.annotator == a], width, height).mean())
        for a in annotators
    ]
    return {
        "query_id": qrel.query_id,
        "corpus_id": qrel.corpus_id,
        "score": qrel.score,
        "width": width,
        "height": height,
        "n_boxes": len(boxes),
        "n_annotators": len(annotators),
        "invalid_boxes": sum(b.x1 >= b.x2 or b.y1 >= b.y2 for b in boxes),
        "out_of_page_boxes": sum(
            b.x1 < -TOLERANCE_PX
            or b.y1 < -TOLERANCE_PX
            or b.x2 > width + TOLERANCE_PX
            or b.y2 > height + TOLERANCE_PX
            for b in boxes
        ),
        # share of the page inside one annotator's boxes (mean over annotators)
        "evidence_share": float(np.mean(per_annotator)) if per_annotator else 0.0,
    }


def audit_corpus(corpus: CorpusData) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pairs = [q for qs in corpus.qrels.values() for q in qs]
    rows = []
    sizes: dict[int, tuple[int, int]] = {}
    for q in pairs:
        if not q.boxes:
            continue
        if q.corpus_id not in sizes:
            sizes[q.corpus_id] = page_size(corpus, q.corpus_id)
        rows.append(audit_pair(q, *sizes[q.corpus_id]))
    share = np.array([r["evidence_share"] for r in rows]) if rows else np.zeros(1)
    summary = {
        "corpus": corpus.name,
        "relevant_pairs": len(pairs),
        "pairs_with_boxes": len(rows),
        "boxes": sum(r["n_boxes"] for r in rows),
        "two_annotators": round(float(np.mean([r["n_annotators"] > 1 for r in rows])), 4)
        if rows
        else 0.0,
        "invalid_boxes": sum(r["invalid_boxes"] for r in rows),
        "out_of_page_boxes": sum(r["out_of_page_boxes"] for r in rows),
        "landscape_pages": sum(w > h for w, h in sizes.values()),
        "evidence_share_p10": round(float(np.quantile(share, 0.1)), 4),
        "evidence_share_median": round(float(np.median(share)), 4),
        "evidence_share_p90": round(float(np.quantile(share, 0.9)), 4),
    }
    return summary, rows


def sample_pairs(corpus: CorpusData, n: int, seed: int = 0) -> list[Qrel]:
    pairs = sorted(
        (q for qs in corpus.qrels.values() for q in qs if q.boxes),
        key=lambda q: (q.query_id, q.corpus_id),
    )
    return random.Random(seed).sample(pairs, min(n, len(pairs)))


def draw_pair(corpus: CorpusData, qrel: Qrel, out_path: str | Path, max_side: int = 900) -> Path:
    """Page with its evidence boxes (left) and the boxed region at full resolution (right)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from vdrloc.viz.overlay import ANNOTATOR_COLORS

    image = corpus.image(qrel.corpus_id)
    width, height = image.size
    query = corpus.queries[qrel.query_id]
    clipped = [b.clipped(width, height) for b in qrel.boxes]
    pad = 40
    x1 = max(0, min(b.x1 for b in clipped) - pad)
    y1 = max(0, min(b.y1 for b in clipped) - pad)
    x2 = min(width, max(b.x2 for b in clipped) + pad)
    y2 = min(height, max(b.y2 for b in clipped) + pad)
    crop = image.crop((x1, y1, x2, y2))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1, 1.25]}, dpi=90
    )
    scale = min(1.0, max_side / max(width, height))
    ax1.imshow(image.resize((round(width * scale), round(height * scale))))
    for b in clipped:
        color = ANNOTATOR_COLORS[b.annotator % len(ANNOTATOR_COLORS)]
        ax1.add_patch(
            Rectangle(
                (b.x1 * scale, b.y1 * scale),
                b.width * scale,
                b.height * scale,
                fill=False,
                lw=2,
                ec=color,
            )
        )
        ax2.add_patch(
            Rectangle((b.x1 - x1, b.y1 - y1), b.width, b.height, fill=False, lw=2, ec=color)
        )
    ax2.imshow(crop)
    for ax in (ax1, ax2):
        ax.set_axis_off()
    answer = textwrap.shorten(query.answer or "", 220)
    title = "\n".join(textwrap.wrap(query.text, 120))
    fig.suptitle(
        f"{title}\nanswer: {answer}\n{corpus.name} q{qrel.query_id} p{qrel.corpus_id} · "
        f"grade {qrel.score} · {', '.join(qrel.content_types)} · {len(clipped)} box(es)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def draw_sample(corpus: CorpusData, n: int, out_dir: str | Path, seed: int = 0) -> Sequence[Path]:
    return [
        draw_pair(corpus, q, Path(out_dir) / f"{corpus.name}_q{q.query_id}_p{q.corpus_id}.png")
        for q in sample_pairs(corpus, n, seed)
    ]
