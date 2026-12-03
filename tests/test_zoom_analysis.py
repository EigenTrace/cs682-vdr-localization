"""RQ3 analysis: offline k x weight sweep, saved cells, per-type report, figure examples."""

import json

import numpy as np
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


# ---- full-page control: the hi-res crop encoder shares the loaded weights ----------------------------
def test_hires_config_shares_the_model():
    from vdrloc.config import load_config
    from vdrloc.pipeline import _same_model

    base = load_config("configs/retrievers/colqwen2_5.yaml")
    hires = load_config("configs/retrievers/colqwen2_5_hires.yaml")
    assert _same_model(base, hires)
    assert not _same_model(base, {**hires, "dtype": "float32"})
    assert not _same_model(base, load_config("configs/retrievers/colsmol.yaml"))
    assert not _same_model(FAKE, FAKE)  # only real late-interaction models are shared


def test_crop_encoder_uses_with_processor_when_only_tokens_differ(monkeypatch):
    from vdrloc import pipeline

    class Enc:
        def with_processor(self, tokens, name):
            return ("shared", tokens, name)

    base = {"type": "late_interaction", "family": "colqwen2_5", "name": "colqwen2_5"}
    hires = {**base, "name": "hi", "max_num_visual_tokens": 1536}
    assert pipeline._crop_encoder(Enc(), base, hires, "x") == ("shared", 1536, "hi")
    assert pipeline._crop_encoder(Enc(), base, None, "x") is None
    built = []
    monkeypatch.setattr(pipeline, "build_retriever", lambda c, n, use_cache: built.append(c))
    with pytest.raises(AttributeError):  # other weights -> a separate model is built
        pipeline._crop_encoder(Enc(), base, {**hires, "checkpoint": "other/model"}, "x")
    assert built and built[0]["checkpoint"] == "other/model"


def test_col_encoder_with_processor_keeps_the_model(monkeypatch):
    from vdrloc.retrieval import colpali

    class Proc:
        @classmethod
        def from_pretrained(cls, ckpt, **kw):
            p = cls()
            p.kw = kw
            return p

    monkeypatch.setattr(colpali, "_classes", lambda family: (object, Proc))
    enc = object.__new__(colpali.ColEncoder)
    enc.family, enc.checkpoint, enc.name = "colqwen2_5", "vidore/colqwen2.5-v0.2", "colqwen2_5"
    enc.model, enc.processor = object(), Proc.from_pretrained("x")
    hi = enc.with_processor(1536, "colqwen2_5_hires")
    assert hi.model is enc.model  # same weights object
    assert hi.processor.kw == {"max_num_visual_tokens": 1536} and enc.processor.kw == {}
    assert hi.name == "colqwen2_5_hires" and enc.name == "colqwen2_5"
    enc.family = "colsmol"
    with pytest.raises(ValueError):
        enc.with_processor(1536)


# ---- crops that cover the whole page are not a zoom ---------------------------------------------------
def test_box_area_fraction():
    from vdrloc.rerank.zoom import box_area_fraction

    assert box_area_fraction((0, 0, 100, 50), (100, 100)) == pytest.approx(0.5)
    assert box_area_fraction((0, 0, 100, 100), (100, 100)) == pytest.approx(1.0)


def test_details_record_crop_area_and_grid_reports_it(corpus, base):
    s = run_zoom(corpus, FAKE, {"k": 3, "fraction": 0.05})["system"]
    with open(results_dir(corpus.name, s) / "zoom_details.jsonl") as f:
        areas = [json.loads(line)["area"] for line in f if line.strip()]
    assert all(0 < a <= 1 for a in areas)
    rows = zoom_grid(corpus, [s], weights=[0.5], ks=[3])
    assert rows[0]["median_crop_area"] == pytest.approx(float(np.median(areas)), abs=1e-3)


def test_area_falls_back_to_image_sizes_for_old_runs(corpus, base):
    from vdrloc.rerank.analysis import load_zoom_run, median_crop_area

    s = run_zoom(corpus, FAKE, {"k": 3})["system"]
    z = load_zoom_run(corpus.name, s)
    recorded = median_crop_area(corpus, z)
    z["areas"] = {}  # a run saved before "area" existed
    assert median_crop_area(corpus, z) == pytest.approx(recorded, abs=1e-3)


def test_best_cell_skips_whole_page_crops():
    rows = [
        {
            "mode": "attribution",
            "median_crop_area": "0.99",
            "k": "10",
            "weight": "0.5",
            "ndcg@10": "0.80",
        },
        {
            "mode": "attribution",
            "median_crop_area": "0.15",
            "k": "5",
            "weight": "0.25",
            "ndcg@10": "0.70",
        },
        {
            "mode": "random",
            "median_crop_area": "0.15",
            "k": "5",
            "weight": "0.25",
            "ndcg@10": "0.90",
        },
    ]
    assert best_cell(rows)["ndcg@10"] == "0.70"  # CSV rows (strings) work too
    assert best_cell(rows, max_crop_area=1.0)["ndcg@10"] == "0.80"
    with pytest.raises(ValueError):
        best_cell(rows[:1])
