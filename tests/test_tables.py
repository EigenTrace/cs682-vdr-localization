"""Main results table (vdrloc table) and merging summaries (vdrloc summarize)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from vdrloc.cli import main
from vdrloc.eval.tables import (
    DOWN,
    UP,
    holm,
    render_latex,
    render_markdown,
    results_table,
    system_label,
)
from vdrloc.paths import results_dir
from vdrloc.utils import write_json

CS, HR = "computer_science", "hr"


def _write(corpus: str, system: str, values) -> None:
    per_query = {str(i): {"ndcg@10": float(v), "recall@10": float(v)} for i, v in enumerate(values)}
    write_json(per_query, results_dir(corpus, system) / "per_query.json")


@pytest.fixture
def runs():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.6, size=60)
    for corpus in (CS, HR):
        _write(corpus, "bm25", base)
        _write(corpus, "colqwen2_5", base + 0.2)  # clearly better
        _write(corpus, "colsmol", base - 0.1)  # clearly worse
        _write(corpus, "bge_m3", base + rng.normal(0, 0.01, size=60))  # no real difference
    _write(CS, "colpali", base)  # only on one corpus


def test_holm_matches_the_textbook_procedure():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5]
    assert holm([]) == []


def test_system_labels():
    assert system_label("colqwen2_5") == "ColQwen2.5"
    assert system_label("rrf_bge_m3+colqwen2_5") == "RRF(BGE-M3, ColQwen2.5)"
    assert system_label("colqwen2_5__zoom_attribution_k10_f0.1_w0.5").startswith(
        "ColQwen2.5 + zoom"
    )
    assert system_label("something_new") == "something_new"


def test_markers_follow_the_paired_test(runs):
    rows = results_table([CS, HR], ["bm25", "colqwen2_5", "colsmol", "bge_m3"], "bm25")
    by = {(r["corpus"], r["system"]): r for r in rows}
    assert by[(CS, "colqwen2_5")]["marker"] == UP
    assert by[(CS, "colsmol")]["marker"] == DOWN
    assert by[(CS, "bge_m3")]["marker"] == ""
    assert "marker" not in by[(CS, "bm25")]  # the baseline is not tested against itself
    assert by[(HR, "colqwen2_5")]["p_adjusted"] >= by[(HR, "colqwen2_5")]["p_value"]


def test_rendered_tables(runs):
    systems = ["bm25", "colpali", "colqwen2_5", "colsmol"]
    rows = results_table([CS, HR], systems, "bm25")
    md = render_markdown(rows, [CS, HR], systems)
    lines = md.splitlines()
    assert lines[0] == "| System | C.S. | HR | Mean |"
    colpali = next(line for line in lines if line.startswith("| ColPali"))
    assert colpali.endswith("| – | – |")  # missing on HR, so no mean either
    qwen = next(line for line in lines if line.startswith("| ColQwen2.5"))
    assert qwen.count("**") == 6 and UP in qwen  # best in C.S., HR and the mean column
    tex = render_latex(rows, [CS, HR], systems)
    assert r"\toprule" in tex and r"$^{\uparrow}$" in tex and r"\textbf{" in tex


def test_table_command_writes_three_files(runs, tmp_path, capsys):
    main(
        ["table", "--corpora", CS, HR, "--baseline", "bm25"]
        + ["--systems", "bm25", "colqwen2_5", "rrf_missing", "--out", str(tmp_path)]
    )
    assert "ColQwen2.5" in capsys.readouterr().out
    for ext in ("md", "tex", "csv"):
        assert (tmp_path / f"main_table.{ext}").stat().st_size > 0
    with open(tmp_path / "main_table.csv") as f:
        assert len(list(csv.DictReader(f))) == 4  # 2 corpora x 2 systems found


def test_summarize_keeps_rows_from_other_workspaces(tmp_path):
    out = tmp_path / "summary"
    out.mkdir()
    with open(out / "retrieval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["system", "corpus", "ndcg@10"])
        w.writeheader()
        w.writerow({"system": "colsmol", "corpus": HR, "ndcg@10": "0.4959"})  # someone else's
        w.writerow({"system": "bm25", "corpus": CS, "ndcg@10": "0.1"})  # stale, to be replaced
    metrics = {"system": "bm25", "corpus": CS, "n_queries": 215, "ndcg@10": 0.42}
    write_json(metrics, results_dir(CS, "bm25") / "metrics.json")

    main(["summarize", "--corpora", CS, HR, "--out", str(out)])
    with open(out / "retrieval.csv") as f:
        rows = {(r["corpus"], r["system"]): r for r in csv.DictReader(f)}
    assert set(rows) == {(CS, "bm25"), (HR, "colsmol")}
    assert rows[(CS, "bm25")]["ndcg@10"] == "0.42"

    main(["summarize", "--corpora", CS, "--out", str(out), "--replace"])
    with open(out / "retrieval.csv") as f:
        assert [r["system"] for r in csv.DictReader(f)] == ["bm25"]
