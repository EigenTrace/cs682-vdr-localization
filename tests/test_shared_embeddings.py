"""Reading a teammate's embedding cache from a folder you may not write to ($VDRLOC_EMBEDDINGS)."""

from __future__ import annotations

from vdrloc.paths import embeddings_dir, embeddings_root, workspace
from vdrloc.pipeline import check_cache, run_localization, run_retrieval

FAKE = {"name": "fake", "type": "fake", "grid": [16, 12], "dim": 64}


def _snapshot(root):
    return {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_default_embeddings_root_is_inside_the_workspace():
    assert embeddings_root() == workspace() / "embeddings"


def test_embeddings_can_live_outside_the_workspace(tmp_path, monkeypatch, corpus):
    shared = tmp_path / "shared_embeddings"
    monkeypatch.setenv("VDRLOC_EMBEDDINGS", str(shared))
    assert embeddings_dir("fake", corpus.name) == shared / "fake" / corpus.name

    first, _ = run_retrieval(corpus, FAKE, k=5)  # the owner builds the cache
    assert (shared / "fake" / corpus.name / "manifest.json").exists()
    assert not (workspace() / "embeddings").exists()
    assert (workspace() / "results" / corpus.name / "fake" / "run.trec").exists()
    assert check_cache(corpus.name, "fake")["ok"]

    before = _snapshot(shared)
    again, _ = run_retrieval(corpus, FAKE, k=5)  # a reader: complete cache, nothing to encode
    run_localization(corpus, FAKE)
    assert _snapshot(shared) == before, "reading a complete cache must not write to it"
    assert again["ndcg@10"] == first["ndcg@10"]


def test_cache_only_runs_from_the_cache_without_a_model(corpus):
    import pytest

    from vdrloc.retrieval.factory import build_retriever

    run_retrieval(corpus, FAKE, k=5)  # someone with the model fills the cache
    cache_only = {"name": "fake", "type": "late_interaction", "family": "fake", "cache_only": True}
    a = run_localization(corpus, FAKE, methods=["argmax"], baselines=[], max_pairs=5)
    b = run_localization(corpus, cache_only, methods=["argmax"], baselines=[], max_pairs=5)
    assert a["argmax"]["all"] == b["argmax"]["all"]

    retriever = build_retriever(cache_only, "another_corpus")  # empty cache: nothing to read
    with pytest.raises(RuntimeError, match="cache_only"):
        retriever.encoder.encode_queries(["anything"])
