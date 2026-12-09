"""RQ1 follow-up: how often does a heatmap's hottest cell sit on blank page background?

For every (question, relevant page) pair with boxes, this finds the hottest cell of each heatmap and
checks whether that cell is blank (more than 90% near-white pixels in the original page image). It
reports pointing separately for blank and non-blank peaks, and pointing after masking blank cells
(the peak is taken over non-blank cells only, so the map can no longer point at empty margins). The
centre baseline gets the same mask so the comparison stays fair. Only the page image is used to
decide what is blank; no labels.

    python scripts/rq1_blank_cells.py --corpora core --system colqwen2_5
    python scripts/rq1_blank_cells.py --corpora computer_science --system colsmol

Reads embeddings from ``$VDRLOC_EMBEDDINGS`` (or the workspace) and writes or updates
``results/summary/rq1_blank_cells.csv``.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from vdrloc.data import load_corpus
from vdrloc.data.corpora import resolve_corpora
from vdrloc.localization.attribution import patch_attribution
from vdrloc.localization.baselines import center_prior
from vdrloc.localization.metrics import pointing_hit
from vdrloc.paths import embeddings_dir
from vdrloc.retrieval.cache import EmbeddingCache

METHODS = ("argmax", "argmax_smooth", "argmax_words", "argmax_pads", "max")
WHITE = 245  # grey level counted as background
BLANK_SHARE = 0.9  # a cell is blank if more than this share of its pixels is background
FIELDS = [
    "corpus",
    "system",
    "heatmap",
    "n",
    "pointing",
    "peak_blank_share",
    "pointing_blank_peak",
    "pointing_content_peak",
    "pointing_masked",
    "median_tokens_on_peak",
]


def blank_cells(image, ny: int, nx: int) -> torch.Tensor:
    """(ny, nx) bool: cells whose pixels are more than ``BLANK_SHARE`` near-white."""
    a = np.asarray(image.convert("L"), dtype=np.uint8) > WHITE
    h, w = a.shape
    ys = np.linspace(0, h, ny + 1).astype(int)
    xs = np.linspace(0, w, nx + 1).astype(int)
    out = np.array(
        [[a[ys[r] : ys[r + 1], xs[c] : xs[c + 1]].mean() for c in range(nx)] for r in range(ny)]
    )
    return torch.from_numpy(out > BLANK_SHARE)


def tokens_on_cell(query: torch.Tensor, page, cell: int) -> int:
    """How many query tokens have their best match on grid cell ``cell`` (row-major)."""
    best = (query.float() @ page.embeddings.float().T).argmax(dim=1)
    return int((best == page.grid_index.flatten()[cell]).sum())


def run(corpus_name: str, system: str, methods=METHODS) -> list[dict]:
    corpus = load_corpus(corpus_name)
    cache = EmbeddingCache(embeddings_dir(system, corpus_name))
    queries = cache.load_queries()
    pairs = [(qid, qr) for qid in sorted(corpus.qrels) for qr in corpus.qrels[qid] if qr.boxes]
    pairs.sort(key=lambda t: t[1].corpus_id)  # decode each page image once
    pages = cache.load(sorted({qr.corpus_id for _, qr in pairs}))
    stats = {m: Counter() for m in (*methods, "baseline_center")}
    tokens: dict[str, list[int]] = {m: [] for m in methods}
    mask, mask_page = None, None
    for qid, qrel in pairs:
        page = pages[qrel.corpus_id]
        ny, nx = page.grid_shape
        width, height = page.image_size
        if mask_page != qrel.corpus_id:
            mask, mask_page = blank_cells(corpus.image(qrel.corpus_id), ny, nx), qrel.corpus_id
        q = queries[corpus.queries[qid].text]
        heats = {m: patch_attribution(q, page, m).heatmap for m in methods}
        heats["baseline_center"] = center_prior(ny, nx)
        for m, heat in heats.items():
            peak = int(heat.flatten().argmax())
            blank = bool(mask.flatten()[peak])
            hit = pointing_hit(heat, qrel.boxes, width, height)
            masked = heat.masked_fill(mask, float("-inf")) if not mask.all() else heat
            s = stats[m]
            s["n"] += 1
            s["hit"] += hit
            s["blank"] += blank
            s["hit_blank"] += hit and blank
            s["hit_masked"] += pointing_hit(masked, qrel.boxes, width, height)
            if m in tokens:
                tokens[m].append(tokens_on_cell(q, page, peak))
    rows = []
    for m, s in stats.items():
        n, nb = s["n"], s["blank"]
        rows.append(
            {
                "corpus": corpus_name,
                "system": system,
                "heatmap": m,
                "n": n,
                "pointing": s["hit"] / n,
                "peak_blank_share": nb / n,
                "pointing_blank_peak": s["hit_blank"] / nb if nb else float("nan"),
                "pointing_content_peak": (s["hit"] - s["hit_blank"]) / (n - nb)
                if n > nb
                else float("nan"),
                "pointing_masked": s["hit_masked"] / n,
                "median_tokens_on_peak": float(np.median(tokens[m])) if m in tokens else "",
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--corpora", nargs="+", default=["core"])
    p.add_argument("--system", required=True, help="embedding cache name, e.g. colqwen2_5")
    p.add_argument(
        "--methods",
        nargs="+",
        default=list(METHODS),
        help="heatmaps to check; argmax_words / argmax_pads assume 10 trailing augmentation tokens",
    )
    p.add_argument("--out", default="results/summary/rq1_blank_cells.csv")
    args = p.parse_args()
    out = Path(args.out)
    corpora = resolve_corpora(args.corpora)
    kept = []
    if out.is_file():
        with out.open() as f:
            kept = [
                r
                for r in csv.DictReader(f)
                if not (r["system"] == args.system and r["corpus"] in corpora)
            ]
    rows = kept + [r for name in corpora for r in run(name, args.system, args.methods)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
