"""Evidence-box audit (vdrloc audit-boxes) and the Markdown data table (vdrloc stats --markdown)."""

from __future__ import annotations

from vdrloc.cli import _write_stats_markdown
from vdrloc.data.audit import audit_corpus, audit_pair, draw_pair, sample_pairs
from vdrloc.data.schema import EvidenceBox, Qrel


def test_audit_flags_broken_boxes():
    qrel = Qrel(
        query_id=1,
        corpus_id=2,
        score=2,
        boxes=(
            EvidenceBox(0, 10, 10, 50, 40),  # fine
            EvidenceBox(0, 60, 10, 55, 40),  # corners swapped
            EvidenceBox(1, 80, 80, 130, 90),  # runs past the right edge of a 100 px page
        ),
    )
    row = audit_pair(qrel, width=100, height=100)
    assert row["invalid_boxes"] == 1 and row["out_of_page_boxes"] == 1
    assert row["n_annotators"] == 2 and 0 < row["evidence_share"] < 1


def test_audit_on_the_synthetic_corpus(corpus, tmp_path):
    summary, rows = audit_corpus(corpus)
    assert summary["pairs_with_boxes"] == len(rows) > 0
    assert summary["invalid_boxes"] == 0 and summary["out_of_page_boxes"] == 0
    assert 0 < summary["evidence_share_median"] < 1
    (pair,) = sample_pairs(corpus, 1)
    assert draw_pair(corpus, pair, tmp_path / "pair.png").stat().st_size > 0


def test_stats_markdown_has_totals(tmp_path):
    row = {
        "pages": 10,
        "queries": 4,
        "qrels": 8,
        "qrels_with_boxes": 8,
        "boxes": 9,
        "relevant_pages_per_query": 2.0,
        "top_content_types": "Text:7, Table:1",
    }
    rows = [{**row, "corpus": "computer_science"}, {**row, "corpus": "physics"}]
    path = tmp_path / "stats.md"
    _write_stats_markdown(rows, path)
    text = path.read_text()
    assert "| computer_science | EN | 10 |" in text and "| physics | FR |" in text
    assert "| **core** |  | 10 | 4 |" in text and "| **all shown** |  | 20 | 8 |" in text
