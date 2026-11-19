"""Paired significance tests over queries. Owner: Member A.

Use :func:`paired_randomization_test` (Fisher's randomization / sign-flip test, the standard in IR,
Smucker et al. CIKM 2007) to say whether system B beats system A on a metric, and
:func:`paired_bootstrap_ci` for a 95% confidence interval on the mean difference. Both pair the two
systems query by query, so pass per-query values for the *same* queries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _diffs(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1-D and the same length (one value per query)")
    return b - a


def paired_randomization_test(
    a: Sequence[float], b: Sequence[float], n_resamples: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Two-sided test of mean(b - a) = 0 by randomly flipping the sign of each paired difference."""
    d = _diffs(a, b)
    observed = abs(d.mean()) if d.size else 0.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, d.size))
    null = np.abs((signs * d).mean(axis=1))
    p = (1 + int((null >= observed - 1e-12).sum())) / (n_resamples + 1)
    return {"mean_diff": float(d.mean()) if d.size else 0.0, "p_value": float(p), "n": int(d.size)}


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    d = _diffs(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_resamples, d.size))
    means = d[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def compare_systems(
    per_query_a: Mapping[str, Mapping[str, float]],
    per_query_b: Mapping[str, Mapping[str, float]],
    metric: str,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare two systems' per-query results (from ``evaluate_run``) on the queries both have."""
    qids = sorted(set(per_query_a) & set(per_query_b))
    a = [per_query_a[q][metric] for q in qids]
    b = [per_query_b[q][metric] for q in qids]
    out = paired_randomization_test(a, b, n_resamples, seed)
    out["ci_low"], out["ci_high"] = paired_bootstrap_ci(a, b, n_resamples, seed=seed)
    out["mean_a"], out["mean_b"] = float(np.mean(a)), float(np.mean(b))
    return out
