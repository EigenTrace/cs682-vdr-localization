"""Poster figure: two ColQwen2.5 heatmap examples side by side (hit / miss), cropped (Member A).

    python scripts/poster_examples.py --cache <dir with colqwen2_5/computer_science cache> --out rq1_examples.png

The cache folder needs manifest.json, meta.json, queries.pt and the shards holding pages 1005 and 830
(shard_00003.pt in the shared Drive cache).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from vdrloc.data.vidore import load_corpus
from vdrloc.localization.attribution import patch_attribution
from vdrloc.localization.geometry import peak_window
from vdrloc.retrieval.cache import EmbeddingCache

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--out", default="rq1_examples.png")
args = ap.parse_args()

corpus = load_corpus("computer_science", with_images=True)
cache = EmbeddingCache(args.cache)
qemb = cache.load_queries()

EXAMPLES = [
    (196, 1005, "Hit", "how do heuristics differ from process patterns?"),
    (1, 830, "Miss", "Waterfall vs. V-model: how is testing integrated?"),
]
ASPECT = 0.62  # height / width of each panel's crop

fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.95), dpi=400)
for ax, (qid, pid, tag, label) in zip(axes, EXAMPLES):
    pe = cache.load([pid])[pid]
    w, h = pe.image_size
    query = corpus.queries[qid]
    qrel = next(r for r in corpus.qrels[qid] if r.corpus_id == pid)
    attr = patch_attribution(qemb[query.text], pe, "argmax_smooth")
    heat = attr.heatmap.float().numpy()
    heat = (heat - heat.min()) / (heat.max() - heat.min())
    heat = np.ma.masked_less(heat, 0.15)
    crop = peak_window(attr.heatmap, w, h, 0.1)
    image = corpus.image(pid)
    ax.imshow(image)
    ax.imshow(
        heat, cmap="turbo", alpha=0.55, vmin=0, vmax=1, extent=(0, w, h, 0), interpolation="nearest"
    )
    for b in qrel.boxes:
        ax.add_patch(
            Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, ec="#1a9e3f", lw=2.5)
        )
    x1, y1, x2, y2 = crop
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#f47230", lw=2.5, ls="--"))
    # vertical window: from just above the crop / box to just below the box
    top = max(0, min([b.y1 for b in qrel.boxes] + [y1]) - 120)
    bottom = min(h, top + ASPECT * w)
    ax.set_xlim(60, w - 60)
    ax.set_ylim(bottom, top)
    ax.set_axis_off()
    ax.set_title(f"{tag}  ·  {label}", fontsize=8.5, loc="left", color="#191919")

fig.text(
    0.01,
    0.015,
    "green box = human evidence · colour = ColQwen2.5 heatmap (hot = red) · orange dashes = the crop zoom-in would use",
    fontsize=8,
    color="#4a4a4a",
)
fig.tight_layout(rect=(0, 0.06, 1, 0.96), w_pad=1.2)
fig.savefig(args.out)
print("wrote", args.out)
