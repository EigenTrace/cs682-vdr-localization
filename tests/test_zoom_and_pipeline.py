import numpy as np
import pytest

from vdrloc.cli import main
from vdrloc.paths import results_dir
from vdrloc.rerank.zoom import ZoomConfig, ZoomReranker, crop_image, expand_to_min, random_box_like
from vdrloc.retrieval.base import ranked
from vdrloc.retrieval.late_interaction import LateInteractionRetriever


def test_expand_to_min_keeps_box_on_page():
    box = expand_to_min((0, 0, 10, 10), 1000, 1000, min_side=0.3)
    assert box == (0.0, 0.0, 300.0, 300.0)


def test_random_box_has_same_size():
    b = random_box_like((10, 20, 110, 70), 500, 500, np.random.default_rng(0))
    assert b[2] - b[0] == pytest.approx(100) and b[3] - b[1] == pytest.approx(50)


def test_crop_carries_synthetic_words(corpus):
    img = corpus.image(0)
    crop = crop_image(img, (0, 0, 200, 150))
    assert crop.size == (200, 150)
    assert crop.info["words"] and all(
        x2 <= 200 and y2 <= 150 for _, (_, _, x2, y2) in crop.info["words"]
    )


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        ZoomConfig(mode="magnify")


@pytest.mark.parametrize("mode", ["attribution", "random", "full"])
def test_rerank_keeps_relevant_page_first(corpus, encoder, mode):
    r = LateInteractionRetriever(encoder)
    r.index(corpus)
    queries = corpus.query_list()
    base = r.search(queries, k=8)
    zoom = ZoomReranker(
        encoder, r.page_embedding, corpus.image, ZoomConfig(k=4, mode=mode, weight=0.5)
    )
    new, details = zoom.rerank(base, r.query_embeddings(queries))
    assert len(details) == 4 * len(queries)
    for q in queries:
        order = ranked(new[str(q.query_id)])
        assert order[0] == str(q.query_id)
        assert len(order) == 8  # pages below top-k are kept, underneath
        assert set(order[4:]) == set(ranked(base[str(q.query_id)])[4:])


def test_full_mode_with_same_encoder_reproduces_base_scores(corpus, encoder):
    r = LateInteractionRetriever(encoder)
    r.index(corpus)
    queries = corpus.query_list()[:2]
    base = r.search(queries, k=8)
    new, details = ZoomReranker(
        encoder, r.page_embedding, corpus.image, ZoomConfig(k=3, mode="full", weight=1.0)
    ).rerank(base, r.query_embeddings(queries))
    for d in details:
        assert d["crop"] == pytest.approx(d["base"], rel=1e-3)


def test_smoke_command_end_to_end(isolated_workspace):
    main(["smoke", "--workspace", str(isolated_workspace)])
    assert (results_dir("synthetic", "fake") / "localization_summary.json").exists()
    assert (results_dir("synthetic", "bm25") / "run.trec").exists()


def test_zoom_on_fewer_queries_than_the_base_run(corpus):
    # `vdrloc zoom --max-queries N` loads N queries but reranks a full retrieval run.
    from dataclasses import replace

    from vdrloc.pipeline import run_retrieval, run_zoom

    fake = {"name": "fake", "type": "fake", "grid": [16, 12], "dim": 64}
    run_retrieval(corpus, fake, k=5)
    keep = sorted(corpus.queries)[:2]
    sub = replace(corpus, queries={q: corpus.queries[q] for q in keep})
    metrics = run_zoom(sub, fake, {"k": 3, "weight": 0.5})
    assert metrics["n_queries"] == 2
