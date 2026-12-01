"""RQ2 breakdown: nDCG@10 by content type, pooled over the core corpora (Member A).

Reads ``$VDRLOC_HOME/results/<corpus>/<system>/per_query.json`` and each query's content types
(multi-label: a query counts once for every type among its relevant pages), and writes

- ``results/summary/rq2_by_content_type.csv``  (mean nDCG@10 per type and system)
- ``results/summary/figures/rq2_by_content_type.png``

Usage::

    python scripts/rq2_content_types.py --systems bm25 bge_m3 colqwen2_5 rrf_bm25+colqwen2_5
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from vdrloc.data.corpora import resolve_corpora
from vdrloc.data.vidore import load_corpus
from vdrloc.eval.tables import system_label
from vdrloc.paths import results_dir

TYPES = ["Text", "Table", "Chart", "Infographic", "Image"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # dataviz slots 1-6


def breakdown(corpora, systems):
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for name in corpora:
        corpus = load_corpus(name, with_images=False)
        types = {str(q): list(v.content_types) for q, v in corpus.queries.items()}
        for system in systems:
            pq = json.loads((results_dir(name, system) / "per_query.json").read_text())
            for qid, m in pq.items():
                values["All"][system].append(m["ndcg@10"])
                for t in types.get(qid, []):
                    values[t][system].append(m["ndcg@10"])
    return values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpora", nargs="+", default=["core"])
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--figure-systems", nargs="+", help="subset to plot (default: all, max 6)")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()

    values = breakdown(resolve_corpora(args.corpora), args.systems)
    out = Path(args.out)
    rows = []
    for t in ["All", *TYPES, *sorted(k for k in values if k not in ["All", *TYPES])]:
        if t in values:
            n = len(values[t][args.systems[0]])
            row = {"content_type": t, "n_queries": n}
            row.update({s: round(float(np.mean(values[t][s])), 4) for s in args.systems})
            rows.append(row)
    with open(out / "rq2_by_content_type.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot = (args.figure_systems or args.systems)[: len(COLORS)]
    fig, ax = plt.subplots(figsize=(8.5, 3.6), dpi=200)
    width = 0.8 / len(plot)
    x = np.arange(len(TYPES))
    for i, s in enumerate(plot):
        means = [100 * np.mean(values[t][s]) for t in TYPES]
        ax.bar(
            x + (i - (len(plot) - 1) / 2) * width,
            means,
            width * 0.88,  # a small surface gap between neighbouring bars
            color=COLORS[i],
            label=system_label(s),
            zorder=2,
        )
    counts = {t: len(values[t][plot[0]]) for t in TYPES}
    ax.set_xticks(x, [f"{t}\n(n={counts[t]})" for t in TYPES])
    ax.set_ylabel("nDCG@10 (x100)")
    ax.set_ylim(0, 75)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        ncol=len(plot), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8
    )
    fig.tight_layout()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures" / "rq2_by_content_type.png")
    print(
        f"wrote {out / 'rq2_by_content_type.csv'} and {out / 'figures' / 'rq2_by_content_type.png'}"
    )


if __name__ == "__main__":
    main()
