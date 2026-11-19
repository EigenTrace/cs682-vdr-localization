"""Retrieval metrics with graded relevance. Owner: Member A.

Definitions match ``trec_eval`` / ``pytrec_eval`` (what ViDoRe and MTEB report):

- nDCG@k with *linear* gain: DCG = sum_{i=1..k} rel_i / log2(i + 1); the ideal ranking sorts all
  judged relevant pages by grade.
- Recall@k: share of relevant pages (grade > 0) in the top k.
- MRR@k: 1 / rank of the first relevant page within the top k (0 if none).

Queries that have relevance labels but are missing from a run score 0 on every metric, so a
retriever cannot look better by skipping hard queries. ``tests/test_retrieval_metrics.py`` checks
these numbers against the ``ranx`` library.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from vdrloc.retrieval.base import Run, ranked

DEFAULT_METRICS = ("ndcg@10", "ndcg@5", "recall@1", "recall@5", "recall@10", "mrr@10")
Qrels = dict[str, dict[str, int]]


def _parse(metric: str) -> tuple[str, int | None]:
    name, _, k = metric.partition("@")
    return name.lower(), (int(k) if k else None)


def ndcg_at_k(ranking: Sequence[str], rels: dict[str, int], k: int) -> float:
    gains = [rels.get(d, 0) for d in ranking[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains) if g > 0)
    ideal = sorted((g for g in rels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranking: Sequence[str], rels: dict[str, int], k: int) -> float:
    relevant = {d for d, g in rels.items() if g > 0}
    return len(relevant.intersection(ranking[:k])) / len(relevant) if relevant else 0.0


def mrr_at_k(ranking: Sequence[str], rels: dict[str, int], k: int | None = None) -> float:
    for i, d in enumerate(ranking[:k] if k else ranking):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


_FUNCS = {"ndcg": ndcg_at_k, "recall": recall_at_k, "mrr": mrr_at_k}


def evaluate_run(
    qrels: Qrels, run: Run, metrics: Sequence[str] = DEFAULT_METRICS
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Return ``(mean over queries, per-query values)``. Only queries in ``qrels`` are scored."""
    per_query: dict[str, dict[str, float]] = {}
    for qid, rels in qrels.items():
        ranking = ranked(run.get(qid, {}))
        row = {}
        for m in metrics:
            name, k = _parse(m)
            if name not in _FUNCS:
                raise ValueError(f"Unknown metric {m!r}; use ndcg@k, recall@k or mrr@k")
            if name != "mrr" and k is None:
                raise ValueError(f"{m!r} needs a cutoff, e.g. {name}@10")
            row[m] = _FUNCS[name](ranking, rels, k)
        per_query[qid] = row
    means = {
        m: float(np.mean([r[m] for r in per_query.values()])) if per_query else 0.0 for m in metrics
    }
    return means, per_query
