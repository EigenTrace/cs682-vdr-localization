"""Poster figures from the committed summaries (Member A).

    python scripts/poster_figures.py --out poster/figures

- rq1_localization.png : pointing and Dice@oracle, model vs. baselines, with V3 reference lines
- rq1_colqwen_pointing.png : ColQwen2.5 pointing per core corpus, raw and with blank cells ignored
- rq1_models_pointing.png : pointing of all three retrievers per corpus, as is vs. blank cells ignored
- rq3_zoom_dev.png     : change in nDCG@10 from zoom-in vs. crop size and weight (dev, ColQwen2.5)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SUMMARY = Path("results/summary")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE = "#257de0"
SEQ = ["#9cc3f0", "#4f97e6", "#1b5fae"]  # one hue, light -> dark (weight 0.25, 0.5, 1.0)
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "text.color": INK})


def _read(name: str) -> list[dict]:
    with open(SUMMARY / name, newline="") as f:
        return list(csv.DictReader(f))


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def rq1(out: Path, corpus: str = "computer_science", system: str = "colsmol") -> None:
    rows = {
        r["heatmap"]: r
        for r in _read("localization.csv")
        if r["corpus"] == corpus and r["system"] == system
    }
    order = [
        ("argmax", "ColSmol heatmap"),
        ("baseline_ocr", "OCR word match"),
        ("baseline_center", "Page centre"),
        ("baseline_random", "Random"),
    ]
    order = [(k, label) for k, label in order if k in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=400)
    for ax, metric, title in zip(
        axes, ["pointing", "dice@oracle"], ["Pointing (hit rate)", "Dice of the hottest zone"]
    ):
        vals = [float(rows[k][metric]) for k, _ in order]
        colors = [BLUE if k == "argmax" else "#b5b5b5" for k, _ in order]
        y = range(len(order))[::-1]
        ax.barh(list(y), vals, color=colors, height=0.6, zorder=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=10, color=INK)
        ax.set_yticks(list(y), [label for _, label in order])
        ax.set_xlim(0, 0.75)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="x", color=GRID, zorder=0)
        _clean(ax)
        if metric == "dice@oracle":
            ax.axvline(0.602, color=MUTED, ls="--", lw=1, zorder=1)
            ax.text(0.59, 0.4, "humans\n(V3)", ha="right", va="center", fontsize=9, color=MUTED)
            ax.axvspan(0.065, 0.089, color="#f2a600", alpha=0.25, lw=0, zorder=1)
            ax.set_ylim(-0.95, len(order) - 0.5)
            ax.text(0.095, -0.68, "VLM boxes (V3)", ha="left", va="center", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(out / "rq1_localization.png")
    plt.close(fig)


def rq1_colqwen(out: Path, system: str = "colqwen2_5") -> None:
    corpora = [
        ("computer_science", "Computer science"),
        ("hr", "HR"),
        ("pharmaceuticals", "Pharmaceuticals"),
        ("finance_en", "Finance (EN)"),
    ]
    loc = {
        (r["corpus"], r["heatmap"]): r for r in _read("localization.csv") if r["system"] == system
    }
    blank = {
        (r["corpus"], r["heatmap"]): r
        for r in _read("rq1_blank_cells.csv")
        if r["system"] == system
    }
    bars = [
        ("Heatmap", lambda c: loc[(c, "argmax")]["pointing"], "#9cc3f0"),
        ("Heatmap, blank cells ignored", lambda c: blank[(c, "argmax")]["pointing_masked"], BLUE),
        ("Page centre", lambda c: loc[(c, "baseline_center")]["pointing"], "#8c8c8c"),
        ("Random", lambda c: loc[(c, "baseline_random")]["pointing"], "#c8c8c8"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.5), dpi=400, sharey=True)
    for ax, (corpus, title) in zip(axes, corpora):
        vals = [float(get(corpus)) for _, get, _ in bars]
        y = list(range(len(bars)))[::-1]
        ax.barh(y, vals, color=[c for *_, c in bars], height=0.62, zorder=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=9, color=INK)
        share = float(blank[(corpus, "argmax")]["peak_blank_share"])
        ax.set_title(f"{title}\nhottest cell blank: {share:.0%}", loc="left", fontsize=10)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.grid(axis="x", color=GRID, zorder=0)
        _clean(ax)
    axes[0].set_yticks(list(range(len(bars)))[::-1], [label for label, *_ in bars])
    fig.supxlabel("pointing: hottest cell inside the evidence box (share of pairs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "rq1_colqwen_pointing.png")
    plt.close(fig)


def rq1_models(out: Path) -> None:
    corpora = [
        ("computer_science", "Computer science"),
        ("hr", "HR"),
        ("pharmaceuticals", "Pharmaceuticals"),
        ("finance_en", "Finance (EN)"),
    ]
    models = [("colsmol", "ColSmol"), ("colpali", "ColPali"), ("colqwen2_5", "ColQwen2.5")]
    blank = {(r["system"], r["corpus"], r["heatmap"]): r for r in _read("rq1_blank_cells.csv")}
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.4), dpi=400, sharey=True)
    for ax, (corpus, title) in zip(axes, corpora):
        centre = float(blank[("colqwen2_5", corpus, "baseline_center")]["pointing"])
        ax.axvline(centre, color=MUTED, ls="--", lw=1, zorder=1)
        for y, (system, _) in enumerate(models[::-1]):
            r = blank[(system, corpus, "argmax")]
            raw, masked = float(r["pointing"]), float(r["pointing_masked"])
            ax.plot([raw, masked], [y, y], color="#c9dcf3", lw=3, zorder=2)
            ax.scatter([raw], [y], s=34, color="#9cc3f0", zorder=3)
            ax.scatter([masked], [y], s=34, color=BLUE, zorder=3)
            ax.text(masked + 0.03, y, f"{share_label(r)}", va="center", fontsize=8, color=MUTED)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.grid(axis="x", color=GRID, zorder=0)
        _clean(ax)
    axes[0].set_yticks(range(len(models)), [label for _, label in models[::-1]])
    fig.supxlabel(
        "pointing: light = heatmap as is, dark = blank cells ignored, dashed = page centre; "
        "% = how often the hottest cell is blank",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "rq1_models_pointing.png")
    plt.close(fig)


def share_label(row: dict) -> str:
    return f"{float(row['peak_blank_share']):.0%}"


def rq3(out: Path, k: str = "10") -> None:
    rows = [r for r in _read("zoom_dev_grid_colqwen2_5.csv") if r["k"] == k]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), dpi=400, sharey=True)
    for ax, strategy, title in zip(
        axes, ["peak_window", "top_cells"], ["Window around the peak", "Hottest cells"]
    ):
        for color, w in zip(SEQ, ["0.25", "0.5", "1.0"]):
            pts = sorted(
                (float(r["fraction"]), 100 * float(r["diff"]))
                for r in rows
                if r["crop_strategy"] == strategy and r["weight"] == w
            )
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                "-o",
                color=color,
                lw=2,
                ms=6,
                label=f"w = {w}",
            )
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks([0.05, 0.1, 0.2], ["5%", "10%", "20%"])
        ax.set_xlabel("crop size (share of the page)")
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="y", color=GRID)
        _clean(ax)
    axes[0].set_ylabel("Δ nDCG@10 (points)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "rq3_zoom_dev.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="poster/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    rq1(out)
    rq1_colqwen(out)
    rq1_models(out)
    rq3(out)
    print("wrote", *sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
