"""Figure: one ColQwen2.5 heatmap whose hottest cell is blank background (Member A).

Marks the raw hottest cell and the hottest non-blank cell on the page, with the human evidence box.

    python scripts/rq1_blank_example.py --query-id 0 --corpus-id 157 \
        --out results/summary/figures/rq1_blank_peak_example.png

Needs the ColQwen2.5 computer_science cache under ``$VDRLOC_EMBEDDINGS`` (or the workspace).
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from rq1_blank_cells import blank_cells, tokens_on_cell  # noqa: E402

from vdrloc.data import load_corpus  # noqa: E402
from vdrloc.localization.attribution import patch_attribution  # noqa: E402
from vdrloc.paths import embeddings_dir  # noqa: E402
from vdrloc.retrieval.cache import EmbeddingCache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="computer_science")
    ap.add_argument("--system", default="colqwen2_5")
    ap.add_argument("--query-id", type=int, default=0)
    ap.add_argument("--corpus-id", type=int, default=157)
    ap.add_argument("--out", default="results/summary/figures/rq1_blank_peak_example.png")
    args = ap.parse_args()

    corpus = load_corpus(args.corpus)
    cache = EmbeddingCache(embeddings_dir(args.system, args.corpus))
    page = cache.load([args.corpus_id])[args.corpus_id]
    query = cache.load_queries()[corpus.queries[args.query_id].text]
    qrel = next(q for q in corpus.qrels[args.query_id] if q.corpus_id == args.corpus_id)
    image = corpus.image(args.corpus_id)
    width, height = page.image_size
    ny, nx = page.grid_shape

    heat = patch_attribution(query, page, "argmax").heatmap
    blank = blank_cells(image, ny, nx)
    raw = int(heat.flatten().argmax())
    content = int(heat.masked_fill(blank, float("-inf")).flatten().argmax())
    cw, ch = width / nx, height / ny

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=300)
    ax.imshow(image)
    shown = np.ma.masked_less(heat.numpy(), 0.05 * float(heat.max()))
    ax.imshow(shown, cmap="autumn_r", alpha=0.55, extent=(0, width, height, 0), vmin=0)
    for b in qrel.boxes:
        ax.add_patch(
            Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, lw=2, ec="#1a9e3f")
        )
    for cell, color, label in [
        (raw, "#d62728", f"hottest cell: blank ({tokens_on_cell(query, page, raw)} tokens)"),
        (content, "#257de0", "hottest non-blank cell"),
    ]:
        r, c = divmod(cell, nx)
        ax.add_patch(Rectangle((c * cw, r * ch), cw, ch, fill=False, lw=2.2, ec=color, label=label))
    ys = [b.y1 for b in qrel.boxes] + [b.y2 for b in qrel.boxes]
    rows = [divmod(raw, nx)[0], divmod(content, nx)[0]]
    top = max(0, min(min(ys), min(rows) * ch) - 0.12 * height)
    bottom = min(height, max(max(ys), (max(rows) + 1) * ch) + 0.12 * height)
    ax.set_ylim(bottom, top)
    ax.set_axis_off()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8, frameon=False)
    title = textwrap.fill(corpus.queries[args.query_id].text, 80)
    ax.set_title(title, fontsize=8.5, loc="left")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
