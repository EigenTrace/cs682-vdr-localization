import torch

from vdrloc.data.schema import Query
from vdrloc.retrieval.base import ranked, read_trec, topk_from_scores, write_trec
from vdrloc.retrieval.bm25 import BM25Retriever
from vdrloc.retrieval.cache import EmbeddingCache
from vdrloc.retrieval.dense_text import DenseTextRetriever
from vdrloc.retrieval.late_interaction import LateInteractionRetriever, maxsim, maxsim_matrix


def test_maxsim_matrix_matches_brute_force_with_ragged_lengths():
    g = torch.Generator().manual_seed(0)
    queries = [torch.randn(n, 8, generator=g) for n in (3, 5)]
    pages = [torch.randn(n, 8, generator=g) for n in (4, 9, 2)]
    out = maxsim_matrix(queries, pages, device="cpu", query_batch=1, page_batch=2)
    for i, q in enumerate(queries):
        for j, p in enumerate(pages):
            assert abs(out[i, j].item() - maxsim(q, p)) < 1e-4


def test_topk_and_trec_roundtrip(tmp_path):
    run = topk_from_scores(torch.tensor([[0.1, 0.9, 0.5]]), [7], [10, 11, 12], k=2)
    assert ranked(run["7"]) == ["11", "12"]
    write_trec(run, tmp_path / "run.trec")
    assert read_trec(tmp_path / "run.trec") == {"7": {"11": 0.9, "12": 0.5}}


def test_bm25_finds_the_page_and_tolerates_unknown_words(corpus):
    r = BM25Retriever()
    r.index(corpus)
    queries = corpus.query_list() + [Query("synthetic", 99, "zzzz qqqq")]
    run = r.search(queries, k=3)
    assert all(ranked(run[str(q.query_id)])[0] == str(q.query_id) for q in corpus.query_list())
    assert run["99"] == {}


def test_dense_text_with_injected_encoder(corpus):
    # bag-of-words "encoder": enough to check the plumbing without downloading BGE-M3
    vocab = sorted({w for p in corpus.pages.values() for w in p.markdown.split()})

    def encode(texts):
        import numpy as np

        m = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                if w in vocab:
                    m[i, vocab.index(w)] = 1.0
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)

    r = DenseTextRetriever(encoder=encode)
    r.index(corpus)
    run = r.search(corpus.query_list(), k=1)
    assert all(list(run[str(q)])[0] == str(q) for q in corpus.queries)


def test_late_interaction_retrieves_and_caches(corpus, encoder, tmp_path):
    cache = EmbeddingCache(tmp_path / "emb", meta={"family": "fake"}, shard_size=3)
    r = LateInteractionRetriever(encoder, cache=cache)
    r.index(corpus)
    assert len(cache._manifest["shards"]) == 3  # 8 pages in shards of 3
    run = r.search(corpus.query_list(), k=2)
    assert all(ranked(run[str(q)])[0] == str(q) for q in corpus.queries)
    # second retriever re-uses the cache: nothing to encode
    r2 = LateInteractionRetriever(
        encoder, cache=EmbeddingCache(tmp_path / "emb", meta={"family": "fake"})
    )
    assert r2.cache.missing(sorted(corpus.pages)) == []
    r2.index(corpus)
    assert torch.equal(r2.pages[0].embeddings, r.pages[0].embeddings)
