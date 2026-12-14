"""Build RQ1 comparison figures and a reproducible queue for qualitative review.

Reads existing localization outputs; it never loads models or downloads corpora.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vdrloc.data.corpora import resolve_corpora  # noqa: E402
from vdrloc.paths import workspace  # noqa: E402

CONTENT_TYPES = ("Text", "Table", "Chart", "Infographic", "Image")
METRICS = ("dice@oracle", "pointing")
REFERENCE_DICE = {"V3 VLM 0.065": 0.065, "V3 VLM 0.089": 0.089, "V3 human 0.602": 0.602}


def collect(
    corpora: list[str], systems: list[str], root: Path | None = None
) -> tuple[list[dict], list[dict]]:
    """Return per-content summary rows and missed pairs from saved JSON/JSONL files."""
    root = root or workspace()
    rows, misses = [], []
    for corpus in resolve_corpora(corpora):
        for system in systems:
            folder = root / "results" / corpus / system
            summary_path = folder / "localization_summary.json"
            if not summary_path.is_file():
                raise FileNotFoundError(f"Missing {summary_path}; run vdrloc localize first")
            summary = json.loads(summary_path.read_text())
            for method, values in summary.items():
                if not isinstance(values, dict) or "all" not in values:
                    continue
                for content_type, stats in values.get("by_content_type", {}).items():
                    rows.append(
                        {
                            "corpus": corpus,
                            "system": system,
                            "method": method,
                            "content_type": content_type,
                            **stats,
                        }
                    )
            miss_path = folder / "localization_argmax.jsonl"
            if miss_path.is_file():
                for line in miss_path.read_text().splitlines():
                    item = json.loads(line)
                    if not item["pointing"]:
                        misses.append(
                            {
                                "corpus": corpus,
                                "system": system,
                                "query_id": item["query_id"],
                                "corpus_id": item["corpus_id"],
                                "content_types": ", ".join(item["content_types"]),
                                "dice@oracle": item["dice@oracle"],
                                "spatial_share": item.get("spatial_share", ""),
                                "failure_type": "",
                                "notes": "",
                            }
                        )
    return rows, misses


def write_report(
    corpora: list[str],
    systems: list[str],
    out: Path,
    root: Path | None = None,
    review_limit: int = 100,
) -> tuple[Path, Path, Path]:
    """Save a summary CSV, two-panel figure, and low-Dice missed-pair review queue."""
    rows, misses = collect(corpora, systems, root)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "rq1_by_content_type.csv"
    fields = [
        "corpus",
        "system",
        "method",
        "content_type",
        "n",
        *METRICS,
        "spatial_share",
        "dice@0.05",
        "dice@0.1",
        "dice@0.2",
    ]
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    review = out / "rq1_failure_review.csv"
    misses.sort(key=lambda item: (item["dice@oracle"], item["corpus"], item["query_id"]))
    with review.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(misses[0])
            if misses
            else [
                "corpus",
                "system",
                "query_id",
                "corpus_id",
                "content_types",
                "dice@oracle",
                "spatial_share",
                "failure_type",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(misses[:review_limit])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
    for ax, metric in zip(axes, METRICS, strict=True):
        for system, method in dict.fromkeys((r["system"], r["method"]) for r in rows):
            subset = [r for r in rows if r["system"] == system and r["method"] == method]
            values = []
            for content_type in CONTENT_TYPES:
                group = [r for r in subset if r["content_type"] == content_type and metric in r]
                n = sum(r["n"] for r in group)
                values.append(sum(r[metric] * r["n"] for r in group) / n if n else float("nan"))
            ax.plot(CONTENT_TYPES, values, marker="o", label=f"{system} / {method}")
        if metric == "dice@oracle":
            for name, value in REFERENCE_DICE.items():
                ax.axhline(value, linestyle=":", linewidth=1, label=name)
        ax.set(title=metric, ylabel="Mean score", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("RQ1 localization by content type (pair-weighted means)")
    fig.text(
        0.5,
        -0.03,
        "V3 reference Dice uses predicted boxes; oracle threshold here uses heatmap cells.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout()
    figure = out / "rq1_by_content_type.png"
    fig.savefig(figure, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return table, figure, review
