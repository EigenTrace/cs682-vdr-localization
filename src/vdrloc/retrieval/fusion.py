"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009). Owner: Member B.

``RRF(d) = sum_r w_r / (k + rank_r(d))`` over the runs that retrieved ``d`` (ranks start at 1).
Training-free, and robust to the very different score scales of BM25 and MaxSim.
"""

from __future__ import annotations

from collections.abc import Sequence

from vdrloc.retrieval.base import Run, ranked


def reciprocal_rank_fusion(
    runs: Sequence[Run],
    k: int = 60,
    top_k: int | None = 100,
    weights: Sequence[float] | None = None,
) -> Run:
    if not runs:
        raise ValueError("need at least one run")
    weights = list(weights) if weights is not None else [1.0] * len(runs)
    if len(weights) != len(runs):
        raise ValueError("one weight per run")
    query_ids = sorted({qid for run in runs for qid in run})
    fused: Run = {}
    for qid in query_ids:
        scores: dict[str, float] = {}
        for run, w in zip(runs, weights):
            for rank, doc in enumerate(ranked(run.get(qid, {})), start=1):
                scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
        order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if top_k is not None:
            order = order[:top_k]
        fused[qid] = dict(order)
    return fused
