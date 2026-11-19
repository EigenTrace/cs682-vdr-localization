"""Opt-in tests that touch the Hugging Face Hub. Run with:  pytest -m network   (add -m "network or slow").

They check the two facts the whole project rests on: the ViDoRe V3 schema we parse, and that the
patch grid we recover from a real model matches its image tokens.
"""

import pytest
from PIL import Image


@pytest.mark.network
def test_vidore_v3_schema():
    from vdrloc.data import load_corpus

    c = load_corpus("computer_science", with_images=False, max_queries=5)
    assert len(c.pages) == 1360
    assert len(c.queries) == 5 and all(q.language == "english" for q in c.queries.values())
    qrels = [q for qs in c.qrels.values() for q in qs]
    assert qrels and all(q.score in (1, 2) for q in qrels)
    assert any(q.boxes for q in qrels)


@pytest.mark.network
@pytest.mark.slow
def test_colsmol_grid_matches_tokens():
    pytest.importorskip("colpali_engine")
    from vdrloc.retrieval.colpali import ColEncoder

    enc = ColEncoder("colsmol", device="cpu", dtype="float32")
    page = Image.new("RGB", (1700, 2200), "white")
    (emb,) = enc.encode_images([page])
    assert emb.grid_shape == (32, 32)  # 4 x 4 tiles of 8 x 8 tokens
    assert emb.embeddings.shape[0] > 32 * 32  # plus prompt and global-view tokens
    assert len(set(emb.grid_index.flatten().tolist())) == 32 * 32
    (q,) = enc.encode_queries(["what is a variable?"])
    assert q.shape[1] == emb.embeddings.shape[1] == 128
