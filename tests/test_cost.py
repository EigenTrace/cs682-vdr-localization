from vdrloc.pipeline import run_retrieval
from vdrloc.retrieval.cache import EmbeddingCache
from vdrloc.retrieval.late_interaction import LateInteractionRetriever

FAKE = {"name": "fake", "type": "fake", "grid": [16, 12], "dim": 64}


def test_index_cost_survives_a_resumed_run(corpus, encoder, tmp_path):
    ids = sorted(corpus.pages)
    first = LateInteractionRetriever(encoder, cache=EmbeddingCache(tmp_path, shard_size=3))
    first.index(corpus, page_ids=ids[:5])  # "disconnects" after 5 pages
    cost = first.index_cost()
    assert cost["pages_encoded_this_run"] == 5 and cost["pages_timed"] == 5

    second = LateInteractionRetriever(encoder, cache=EmbeddingCache(tmp_path, shard_size=3))
    second.index(corpus)
    resumed = second.index_cost()
    assert resumed["pages_encoded_this_run"] == len(ids) - 5
    assert resumed["pages_timed"] == len(ids)
    assert resumed["encode_seconds"] >= cost["encode_seconds"]
    assert resumed["embedding_mb_per_page"] > 0


def test_untimed_shards_are_left_out_of_the_rate(corpus, encoder, tmp_path):
    cache = EmbeddingCache(tmp_path)
    cache.write_shard([0], encoder.encode_images([corpus.image(0)]))  # written by older code
    r = LateInteractionRetriever(encoder, cache=cache)
    r.index(corpus, page_ids=[0])
    cost = r.index_cost()
    assert cost["pages_timed"] == 0 and cost["pages_per_second"] is None


def test_query_latency_times_single_queries(corpus, encoder):
    r = LateInteractionRetriever(encoder)
    r.index(corpus)
    lat = r.query_latency(corpus.query_list(), n=3)
    assert lat["latency_queries"] == 3
    assert lat["query_latency_ms"] >= 0 and lat["query_score_ms"] >= 0


def test_metrics_json_records_cost_even_when_fully_cached(corpus):
    run_retrieval(corpus, FAKE, k=5)
    metrics, _ = run_retrieval(corpus, FAKE, k=5)  # everything cached now
    assert metrics["pages_encoded_this_run"] == 0
    assert metrics["pages_timed"] == len(corpus.pages)
    assert metrics["embedding_mb_per_page"] > 0 and "query_latency_ms" in metrics
