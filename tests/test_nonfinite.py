"""NaN embeddings (seen with ColQwen2.5 in fp16 on a T4) must stop a run, not rank first."""

import pytest
import torch

from vdrloc.paths import embeddings_dir
from vdrloc.pipeline import check_cache, run_retrieval
from vdrloc.retrieval.base import topk_from_scores
from vdrloc.retrieval.cache import EmbeddingCache
from vdrloc.retrieval.late_interaction import LateInteractionRetriever, PageEmbedding

FAKE = {"name": "fake", "type": "fake", "grid": [16, 12], "dim": 64}


def _page(value: float) -> PageEmbedding:
    emb = torch.ones(5, 4)
    emb[2, 1] = value
    return PageEmbedding(emb, torch.arange(1, 5).view(2, 2), (10, 10))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e6])  # 1e6 overflows fp16
def test_cache_refuses_non_finite_pages_and_writes_nothing(tmp_path, value):
    cache = EmbeddingCache(tmp_path)
    with pytest.raises(ValueError, match="page 7"):
        cache.write_shard([7], [_page(value)])
    assert cache.ids() == set() and not list(tmp_path.glob("*.pt"))


def test_cache_refuses_non_finite_queries(tmp_path):
    with pytest.raises(ValueError, match="query"):
        EmbeddingCache(tmp_path).save_queries({"q": torch.full((2, 4), float("nan"))})


def test_ranking_refuses_nan_scores():
    scores = torch.tensor([[5.0, float("nan"), 9.0]])
    with pytest.raises(ValueError, match="NaN"):
        topk_from_scores(scores, [0], [10, 11, 12], k=2)


def test_search_without_a_cache_also_refuses_nan(corpus, encoder):
    retriever = LateInteractionRetriever(encoder)
    retriever.index(corpus)
    broken = retriever.pages[3].embeddings.clone()
    broken[0, 0] = float("nan")
    retriever.pages[3] = PageEmbedding(broken, retriever.pages[3].grid_index, (10, 10))
    with pytest.raises(ValueError, match="NaN"):
        retriever.search(corpus.query_list(), k=3)


def test_cache_refuses_to_mix_precisions(tmp_path):
    EmbeddingCache(tmp_path, meta={"family": "x", "dtype": "float16"})
    with pytest.raises(ValueError, match="--set dtype=float16") as err:
        EmbeddingCache(tmp_path, meta={"family": "x", "dtype": "bfloat16"})
    assert "delete the folder" not in str(err.value)


def test_check_cache_passes_a_good_cache_and_fails_a_poisoned_one(corpus):
    run_retrieval(corpus, FAKE, k=3)
    good = check_cache("synthetic", "fake")
    assert good["ok"] and good["pages"] == len(corpus.pages) and good["bad_pages"] == 0

    # a shard written by older code, which did not check for NaN
    shard = next(embeddings_dir("fake", "synthetic").glob("shard_*.pt"))
    payload = torch.load(shard, weights_only=True)
    payload["embeddings"][0][0, 0] = float("nan")
    torch.save(payload, shard)
    bad = check_cache("synthetic", "fake")
    assert not bad["ok"] and bad["bad_pages"] == 1


def test_check_cache_fails_incomplete_or_missing_caches():
    cache = EmbeddingCache(embeddings_dir("x", "computer_science"))
    cache.write_shard([0], [_page(1.0)])
    row = check_cache("computer_science", "x")
    assert row["pages"] == 1 and row["expected_pages"] == 1360 and not row["ok"]
    assert not check_cache("hr", "x")["ok"]
