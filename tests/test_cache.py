import pytest
import torch

from vdrloc.retrieval.cache import EmbeddingCache
from vdrloc.retrieval.late_interaction import PageEmbedding


def _emb(n_tokens=5, grid=(2, 2)):
    return PageEmbedding(
        torch.randn(n_tokens, 4), torch.arange(1, 1 + grid[0] * grid[1]).view(*grid), (100, 200)
    )


def test_roundtrip_and_missing(tmp_path):
    c = EmbeddingCache(tmp_path, meta={"family": "x"})
    c.write_shard([1, 2], [_emb(), _emb()])
    assert c.missing([1, 2, 3]) == [3]
    loaded = c.load([2])
    assert set(loaded) == {2}
    assert loaded[2].image_size == (100, 200) and loaded[2].embeddings.dtype == torch.float16
    with pytest.raises(KeyError):
        c.load([3])


def test_reopening_with_a_different_model_is_refused(tmp_path):
    EmbeddingCache(tmp_path, meta={"family": "colsmol", "checkpoint": "a"})
    with pytest.raises(ValueError, match="checkpoint"):
        EmbeddingCache(tmp_path, meta={"family": "colsmol", "checkpoint": "b"})


def test_resume_after_interruption(tmp_path):
    c = EmbeddingCache(tmp_path)
    c.write_shard([1], [_emb()])
    (tmp_path / "shard_00001.pt.tmp").write_bytes(b"half-written")  # simulated crash mid-write
    c2 = EmbeddingCache(tmp_path)
    assert c2.missing([1, 2]) == [2]


def test_query_cache(tmp_path):
    c = EmbeddingCache(tmp_path)
    c.save_queries({"hello": torch.ones(3, 4)})
    assert torch.equal(c.load_queries()["hello"].float(), torch.ones(3, 4))


def test_shard_cost_is_kept_across_reopening(tmp_path):
    c = EmbeddingCache(tmp_path)
    c.write_shard([1], [_emb()], info={"encode_seconds": 2.5, "device": "L4"})
    c.save_queries({"hello": torch.ones(3, 4)})
    again = EmbeddingCache(tmp_path)
    (shard,) = again.shard_info()
    assert shard["encode_seconds"] == 2.5 and shard["device"] == "L4" and shard["ids"] == [1]
    assert 0 < again.page_bytes() < again.size_bytes()  # queries.pt is not page storage
