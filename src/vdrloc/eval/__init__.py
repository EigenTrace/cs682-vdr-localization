"""Evaluation: retrieval metrics, significance tests, per-type breakdowns. Owner: Member A."""

from vdrloc.eval.breakdown import breakdown, query_groups
from vdrloc.eval.retrieval_metrics import (
    DEFAULT_METRICS,
    evaluate_run,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from vdrloc.eval.significance import compare_systems, paired_bootstrap_ci, paired_randomization_test

__all__ = [
    "DEFAULT_METRICS",
    "breakdown",
    "compare_systems",
    "evaluate_run",
    "mrr_at_k",
    "ndcg_at_k",
    "paired_bootstrap_ci",
    "paired_randomization_test",
    "query_groups",
    "recall_at_k",
]
