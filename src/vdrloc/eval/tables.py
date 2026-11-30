"""The main results table: systems x corpora with significance markers. Owner: Member A.

For each corpus, every system is compared with the baseline query by query (paired randomization
test, :mod:`vdrloc.eval.significance`). p-values are Holm-corrected within each corpus, because
several systems are tested against the same baseline. A cell is marked ``↑`` (significantly better
than the baseline) or ``↓`` (significantly worse); the best system per column is bold.

Inputs are the ``per_query.json`` files that ``vdrloc retrieve`` / ``fuse`` / ``zoom`` write, so the
table can be rebuilt at any time from the workspace. Outputs: Markdown (slides, README), LaTeX
(report, needs ``booktabs``) and a long-format CSV with every number behind the markers.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vdrloc.eval.significance import compare_systems
from vdrloc.paths import results_dir
from vdrloc.utils import read_json

CORPUS_LABELS = {
    "computer_science": "C.S.",
    "hr": "HR",
    "pharmaceuticals": "Pharma.",
    "finance_en": "Fin. (EN)",
    "industrial": "Industrial",
    "physics": "Physics",
    "energy": "Energy",
    "finance_fr": "Fin. (FR)",
}
SYSTEM_LABELS = {
    "bm25": "BM25",
    "bge_m3": "BGE-M3",
    "colpali": "ColPali",
    "colqwen2_5": "ColQwen2.5",
    "colqwen2_5_hires": "ColQwen2.5 (hi-res)",
    "colsmol": "ColSmol-256M",
}
UP, DOWN = "↑", "↓"


def system_label(name: str) -> str:
    if name in SYSTEM_LABELS:
        return SYSTEM_LABELS[name]
    if name.startswith("rrf_"):
        return "RRF(" + ", ".join(system_label(s) for s in name[4:].split("+")) + ")"
    if "__zoom_" in name:
        base, _, rest = name.partition("__zoom_")
        return f"{system_label(base)} + zoom ({rest})"
    return name


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _per_query(corpus: str, system: str) -> dict | None:
    path = results_dir(corpus, system) / "per_query.json"
    return read_json(path) if path.exists() else None


def results_table(
    corpora: Sequence[str],
    systems: Sequence[str],
    baseline: str,
    metric: str = "ndcg@10",
    alpha: float = 0.05,
    correction: str = "holm",
    n_resamples: int = 10_000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One row per (corpus, system) found in the workspace, with the test against ``baseline``.

    Missing runs are skipped (they show as "–" in the rendered tables). The baseline row itself has
    no test. ``correction`` is ``"holm"`` or ``"none"``.
    """
    if correction not in ("holm", "none"):
        raise ValueError("correction must be 'holm' or 'none'")
    rows: list[dict[str, Any]] = []
    for corpus in corpora:
        base = _per_query(corpus, baseline)
        tested: list[dict[str, Any]] = []
        for system in systems:
            pq = _per_query(corpus, system)
            if pq is None:
                continue
            row: dict[str, Any] = {
                "corpus": corpus,
                "system": system,
                "metric": metric,
                "mean": float(np.mean([v[metric] for v in pq.values()])),
                "n_queries": len(pq),
                "baseline": baseline,
            }
            if base is not None and system != baseline:
                row.update(compare_systems(base, pq, metric, n_resamples=n_resamples, seed=seed))
                tested.append(row)
            rows.append(row)
        adjusted = holm([r["p_value"] for r in tested]) if correction == "holm" else None
        for i, r in enumerate(tested):
            r["p_adjusted"] = adjusted[i] if adjusted is not None else r["p_value"]
            significant = r["p_adjusted"] < alpha
            r["marker"] = (UP if r["mean_diff"] > 0 else DOWN) if significant else ""
    return rows


def _grid(rows: list[dict], corpora: Sequence[str], systems: Sequence[str]):
    cells = {(r["corpus"], r["system"]): r for r in rows}
    present_corpora = [c for c in corpora if any((c, s) in cells for s in systems)]
    present_systems = [s for s in systems if any((c, s) in cells for c in corpora)]
    best = {}
    for c in present_corpora:
        vals = [cells[(c, s)]["mean"] for s in present_systems if (c, s) in cells]
        best[c] = max(vals) if vals else None
    means = {}
    for s in present_systems:
        vals = [cells[(c, s)]["mean"] for c in present_corpora if (c, s) in cells]
        # the average is only meaningful when the system ran on every corpus in the table
        means[s] = float(np.mean(vals)) if len(vals) == len(present_corpora) else None
    vals = [v for v in means.values() if v is not None]
    best["__mean__"] = max(vals) if vals else None
    return cells, present_corpora, present_systems, best, means


def _num(v: float, scale: float) -> str:
    return f"{v * scale:.1f}" if scale != 1 else f"{v:.3f}"


def render_markdown(
    rows: list[dict], corpora: Sequence[str], systems: Sequence[str], scale: float = 100.0
) -> str:
    cells, cs, ss, best, means = _grid(rows, corpora, systems)
    if not cs:
        return ""
    metric = rows[0]["metric"]
    head = ["System", *[CORPUS_LABELS.get(c, c) for c in cs], "Mean"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * (len(head) - 1)]
    for s in ss:
        out = [system_label(s)]
        for c in cs:
            r = cells.get((c, s))
            if r is None:
                out.append("–")
                continue
            txt = _num(r["mean"], scale) + r.get("marker", "")
            out.append(f"**{txt}**" if math.isclose(r["mean"], best[c]) else txt)
        m = means[s]
        if m is None:
            out.append("–")
        else:
            txt = _num(m, scale)
            out.append(f"**{txt}**" if math.isclose(m, best["__mean__"]) else txt)
        lines.append("| " + " | ".join(out) + " |")
    base = rows[0]["baseline"]
    unit = " (x100)" if scale == 100 else ""
    lines.append("")
    lines.append(
        f"{metric}{unit}. {UP} / {DOWN}: significantly better / worse than "
        f"{system_label(base)} (paired randomization test, Holm-corrected per corpus, p < 0.05). "
        "Bold: best in column. Mean: average over the corpora shown."
    )
    return "\n".join(lines) + "\n"


def _tex(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def render_latex(
    rows: list[dict], corpora: Sequence[str], systems: Sequence[str], scale: float = 100.0
) -> str:
    cells, cs, ss, best, means = _grid(rows, corpora, systems)
    if not cs:
        return ""
    marks = {UP: r"$^{\uparrow}$", DOWN: r"$^{\downarrow}$", "": ""}
    head = ["System", *[CORPUS_LABELS.get(c, c) for c in cs], "Mean"]
    out = [
        r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}",
        r"\toprule",
        " & ".join(_tex(h) for h in head) + r" \\",
        r"\midrule",
    ]
    for s in ss:
        row = [_tex(system_label(s))]
        for c in cs:
            r = cells.get((c, s))
            if r is None:
                row.append("--")
                continue
            num = _num(r["mean"], scale)
            num = rf"\textbf{{{num}}}" if math.isclose(r["mean"], best[c]) else num
            row.append(num + marks[r.get("marker", "")])
        m = means[s]
        if m is None:
            row.append("--")
        else:
            num = _num(m, scale)
            row.append(rf"\textbf{{{num}}}" if math.isclose(m, best["__mean__"]) else num)
        out.append(" & ".join(row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def write_tables(
    rows: list[dict],
    corpora: Sequence[str],
    systems: Sequence[str],
    out_dir: str | Path,
    name: str = "main_table",
    scale: float = 100.0,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "md": out_dir / f"{name}.md",
        "tex": out_dir / f"{name}.tex",
        "csv": out_dir / f"{name}.csv",
    }
    paths["md"].write_text(render_markdown(rows, corpora, systems, scale))
    paths["tex"].write_text(render_latex(rows, corpora, systems, scale))
    cols = [
        "corpus",
        "system",
        "metric",
        "mean",
        "n_queries",
        "baseline",
        "mean_diff",
        "ci_low",
        "ci_high",
        "p_value",
        "p_adjusted",
        "marker",
    ]
    with open(paths["csv"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return paths
