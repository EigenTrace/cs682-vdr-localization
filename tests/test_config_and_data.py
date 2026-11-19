import pytest

from vdrloc.config import apply_overrides, load_config, save_config
from vdrloc.data.corpora import CORPORA, SUBSETS, resolve_corpora
from vdrloc.data.schema import EvidenceBox, Qrel


def test_overrides_are_parsed_as_yaml():
    cfg = apply_overrides(
        {"a": 1, "zoom": {"k": 10}}, ["a=2", "zoom.weight=0.5", "name=colsmol", "x=null"]
    )
    assert cfg == {"a": 2, "zoom": {"k": 10, "weight": 0.5}, "name": "colsmol", "x": None}


def test_override_requires_equals_sign():
    with pytest.raises(ValueError):
        apply_overrides({}, ["oops"])


def test_config_roundtrip(tmp_path):
    save_config({"name": "bm25", "k1": 1.2}, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml", ["k1=0.9"]) == {"name": "bm25", "k1": 0.9}


def test_subsets_expand_and_deduplicate():
    assert resolve_corpora(["dev", "core"]) == SUBSETS["core"]
    assert resolve_corpora("all") == list(CORPORA)


def test_unknown_corpus_raises():
    with pytest.raises(ValueError, match="Unknown corpus"):
        resolve_corpora(["nuclear"])  # private V3 corpus, not downloadable


def test_core_subset_is_english_documents_only():
    assert all(CORPORA[c].doc_language == "en" for c in SUBSETS["core"])
    assert "computer_science" in SUBSETS["dev"]
    assert not set(SUBSETS["dev"]) & set(SUBSETS["core_test"])  # never report on the tuning corpus


def test_box_clipping_fixes_swapped_corners():
    b = EvidenceBox(0, 120, 50, -10, 900).clipped(100, 800)
    assert (b.x1, b.y1, b.x2, b.y2) == (0, 50, 100, 800)


def test_boxes_grouped_by_annotator():
    q = Qrel(
        1,
        2,
        2,
        ("Text",),
        (EvidenceBox(0, 0, 0, 1, 1), EvidenceBox(1, 0, 0, 2, 2), EvidenceBox(0, 5, 5, 6, 6)),
    )
    groups = q.boxes_by_annotator()
    assert sorted(groups) == [0, 1] and len(groups[0]) == 2


def test_synthetic_corpus_is_consistent(corpus):
    assert len(corpus.pages) == len(corpus.queries) == 8
    rel = corpus.relevance()
    assert rel["3"] == {"3": 2}
    img = corpus.image(3)
    assert img.size == (400, 520) and len(img.info["words"]) == 24
    s = corpus.summary()
    assert s["qrels_with_boxes"] == 8 and s["queries"] == 8
