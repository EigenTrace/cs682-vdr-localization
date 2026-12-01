"""RQ3 analysis: offline k x weight sweep, saved cells, per-type report, figure examples."""

import pytest

from vdrloc.cli import main
from vdrloc.paths import results_dir
from vdrloc.pipeline import run_retrieval, run_zoom
from vdrloc.rerank.analysis import (
    best_cell,
    materialize,
    pick_examples,
    zoom_grid,
    zoom_report,
)
from vdrloc.retrieval.base import ranked, read_trec, write_trec
from vdrloc.utils import read_json

FAKE = {"name": "fake", "type": "fake", "grid": [16, 12], "dim": 64}


@pytest.fixture
def base(corpus):
    run_retrieval(corpus, FAKE, k=8)
    return "fake"


@pytest.mark.parametrize("mode", ["attribution", "random"])
def test_offline_sweep_matches_a_direct_run(corpus, base, mode):
    big = run_zoom(corpus, FAKE, {"k": 8, "weight": 0.5, "mode": mode})["system"]
    direct = run_zoom(corpus, FAKE, {"k": 5, "weight": 1.0, "mode": mode})
    derived = materialize(corpus, big, k=5, weight=1.0)
    assert derived["system"] == direct["system"]  # same folder name as the direct run
    assert derived["ndcg@10"] == pytest.approx(direct["ndcg@10"])
    # rankings are identical, query by query
    run = read_trec(results_dir(corpus.name, direct["system"]) / "run.trec")
    from vdrloc.rerank.analysis import load_zoom_run, rerank_from_crops

    z = load_zoom_run(corpus.name, big)
    swept = rerank_from_crops(
        read_trec(results_dir(corpus.name, base) / "run.trec"), z["crops"], 5, 1.0
    )
    for q in run:
        assert ranked(run[q]) == ranked(swept[q])


def test_grid_rows_and_best_cell(corpus, base):
    s = run_zoom(corpus, FAKE, {"k": 8, "weight": 0.5})["system"]
    rows = zoom_grid(corpus, [s], weights=[0.25, 1.0], ks=[5, 8, 20])
    assert len(rows) == 4  # k=20 is above the saved run's k and skipped
    assert {r["k"] for r in rows} == {5, 8}
    assert all(r["n_queries"] == len(corpus.queries) for r in rows)
    best = best_cell(rows)
    assert best["ndcg@10"] == max(r["ndcg@10"] for r in rows)


def test_crop_strategy_gets_its_own_folder(corpus, base):
    a = run_zoom(corpus, FAKE, {"k": 3, "crop_strategy": "peak_window"})["system"]
    b = run_zoom(corpus, FAKE, {"k": 3, "crop_strategy": "top_cells"})["system"]
    assert a != b and b.endswith("_top_cells")
    assert read_json(results_dir(corpus.name, a) / "metrics.json")["extra_encodings_per_query"] == 3


def test_report_by_content_type(corpus, base):
    s = run_zoom(corpus, FAKE, {"k": 3})["system"]
    rows = zoom_report(corpus, base, [s], groups=["Table", "Chart"])
    by = {r["group"]: r for r in rows}
    assert by["all"]["n"] == len(corpus.queries)
    assert by["Table"]["n"] == sum("Table" in q.content_types for q in corpus.queries.values())
    assert by["Chart"]["n"] == 0 and "p_value" not in by["Chart"]


def test_examples_and_figure(corpus, base, isolated_workspace):
    # Demote each relevant page to rank 2 by a hair, so zoom-in (high weight) can lift it back.
    path = results_dir(corpus.name, base) / "run.trec"
    run = read_trec(path)
    for q, scores in run.items():
        order = ranked(scores)
        scores[q] = scores[order[1]] - 1e-4
    write_trec(run, path, tag=base)
    s = run_zoom(corpus, FAKE, {"k": 4, "weight": 5.0})["system"]
    picks = pick_examples(corpus, s, n=3)
    assert picks and all(p["rank_after"] < p["rank_before"] for p in picks)

    main(
        [
            "zoom-figure",
            "--retriever",
            _fake_yaml(isolated_workspace),
            "--corpus",
            "synthetic",
            "--system",
            s,
            "--n",
            "2",
            "--out",
            str(isolated_workspace / "fig.png"),
        ]
    )
    assert (isolated_workspace / "fig.png").stat().st_size > 0


def _fake_yaml(tmp):
    import yaml

    p = tmp / "fake.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(FAKE))
    return str(p)
