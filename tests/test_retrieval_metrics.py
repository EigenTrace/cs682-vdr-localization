import math

import pytest

from vdrloc.eval.retrieval_metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k

QRELS = {"q1": {"a": 2, "b": 1, "c": 1}, "q2": {"x": 1}}
RUN = {"q1": {"b": 3.0, "z": 2.0, "a": 1.0}, "q2": {"y": 1.0, "x": 0.5}}


def test_ndcg_by_hand():
    # ranking b(1), z(0), a(2); ideal a(2), b(1), c(1)
    dcg = 1 / math.log2(2) + 2 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(["b", "z", "a"], QRELS["q1"], 10) == pytest.approx(dcg / idcg)


def test_recall_and_mrr():
    assert recall_at_k(["b", "z", "a"], QRELS["q1"], 2) == pytest.approx(1 / 3)
    assert mrr_at_k(["y", "x"], QRELS["q2"], 10) == 0.5
    assert mrr_at_k(["y", "x"], QRELS["q2"], 1) == 0.0


def test_missing_query_scores_zero():
    means, per_query = evaluate_run(QRELS, {"q1": RUN["q1"]}, ["ndcg@10"])
    assert per_query["q2"]["ndcg@10"] == 0.0
    assert means["ndcg@10"] == pytest.approx(per_query["q1"]["ndcg@10"] / 2)


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        evaluate_run(QRELS, RUN, ["map@10"])


def test_matches_ranx():
    ranx = pytest.importorskip("ranx")
    metrics = ["ndcg@10", "ndcg@2", "recall@1", "recall@10", "mrr@10"]
    ours, _ = evaluate_run(QRELS, RUN, metrics)
    theirs = ranx.evaluate(ranx.Qrels(QRELS), ranx.Run(RUN), metrics)
    for m in metrics:
        assert ours[m] == pytest.approx(theirs[m], abs=1e-6), m
