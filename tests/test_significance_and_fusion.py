import numpy as np
import pytest

from vdrloc.eval.breakdown import breakdown
from vdrloc.eval.significance import compare_systems, paired_bootstrap_ci, paired_randomization_test
from vdrloc.retrieval.fusion import reciprocal_rank_fusion


def test_identical_systems_are_not_significant():
    a = np.random.default_rng(0).random(50)
    assert paired_randomization_test(a, a)["p_value"] == 1.0


def test_large_consistent_gain_is_significant():
    rng = np.random.default_rng(1)
    a = rng.random(100)
    out = paired_randomization_test(a, a + 0.2 + 0.01 * rng.standard_normal(100), n_resamples=2000)
    assert out["p_value"] < 0.01 and out["mean_diff"] == pytest.approx(0.2, abs=0.01)


def test_bootstrap_ci_contains_mean_diff():
    rng = np.random.default_rng(2)
    a, b = rng.random(80), rng.random(80)
    lo, hi = paired_bootstrap_ci(a, b, n_resamples=2000)
    assert lo <= float(np.mean(b - a)) <= hi


def test_compare_uses_common_queries():
    pa = {"1": {"m": 0.1}, "2": {"m": 0.2}, "3": {"m": 0.3}}
    pb = {"1": {"m": 0.5}, "2": {"m": 0.6}}
    out = compare_systems(pa, pb, "m", n_resamples=200)
    assert out["n"] == 2 and out["mean_diff"] == pytest.approx(0.4)


def test_rrf_by_hand():
    run1 = {"q": {"a": 3.0, "b": 2.0}}
    run2 = {"q": {"b": 9.0, "c": 1.0}}
    fused = reciprocal_rank_fusion([run1, run2], k=60)["q"]
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert list(fused) == ["b", "a", "c"]


def test_breakdown_counts_multilabel_queries_in_each_group():
    per_query = {"1": {"m": 1.0}, "2": {"m": 0.0}}
    groups = {"1": ["Table", "Text"], "2": ["Text"]}
    out = breakdown(per_query, groups, "m")
    assert out["Text"] == {"n": 2, "mean": 0.5} and out["Table"] == {"n": 1, "mean": 1.0}
