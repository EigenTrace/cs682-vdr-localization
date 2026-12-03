"""RQ3 analysis on top of saved zoom runs. Owner: Member E.

Encoding crops is the only expensive part of zoom-in reranking, and the crop scores do not depend on
``weight``; the top-k crops of a smaller ``k`` are also a prefix of a larger ``k``'s (same pages,
same boxes, same random draws). So one GPU run per (mode, crop strategy, fraction) at the largest
``k`` gives every (k, weight) cell of the grid offline, from its ``zoom_details.jsonl``:

- :func:`zoom_grid`      sweep k x weight for saved runs, with significance vs. the base run
- :func:`materialize`    save one grid cell as a regular result folder (run.trec, per_query.json, ...)
- :func:`zoom_report`    significance overall and per content type (Table / Chart pages)
- :func:`pick_examples`  queries whose first relevant page moved up the most, for the figure
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from vdrloc.config import load_config
from vdrloc.data.corpus import CorpusData
from vdrloc.eval.breakdown import query_groups
from vdrloc.eval.retrieval_metrics import DEFAULT_METRICS, evaluate_run
from vdrloc.eval.significance import compare_systems
from vdrloc.paths import results_dir
from vdrloc.rerank.zoom import ZoomConfig, box_area_fraction, combine_scores
from vdrloc.retrieval.base import Run, ranked, read_trec
from vdrloc.utils import read_json, write_json, write_jsonl

DEFAULT_WEIGHTS = (0.25, 0.5, 1.0)
DEFAULT_KS = (5, 10)


# ---- saved runs ------------------------------------------------------------------------------------
def load_zoom_run(corpus_name: str, system: str) -> dict[str, Any]:
    """Config, base system and crop scores ``{qid: {corpus_id: crop}}`` of a saved zoom run."""
    out = results_dir(corpus_name, system)
    metrics = read_json(out / "metrics.json")
    crops: dict[str, dict[str, float]] = defaultdict(dict)
    boxes: dict[str, dict[str, list[float]]] = defaultdict(dict)
    areas: dict[str, dict[str, float]] = defaultdict(dict)
    with open(out / "zoom_details.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                crops[str(d["query_id"])][str(d["corpus_id"])] = float(d["crop"])
                boxes[str(d["query_id"])][str(d["corpus_id"])] = d["box"]
                if "area" in d:
                    areas[str(d["query_id"])][str(d["corpus_id"])] = float(d["area"])
    cfg = load_config(out / "config.yaml") if (out / "config.yaml").exists() else {}
    crop_cfg = cfg.get("crop_retriever")
    return {
        "system": system,
        "base_system": metrics["base_system"],
        "zoom": cfg.get("zoom") or metrics.get("zoom", {}),
        "crops": dict(crops),
        "boxes": dict(boxes),
        "areas": dict(areas),
        "crop_retriever": crop_cfg.get("name") if isinstance(crop_cfg, dict) else None,
    }


def median_crop_area(corpus: CorpusData, z: dict[str, Any]) -> float | None:
    """Median share of the page the run's crops cover (1.0 = no zoom at all). Runs saved before
    ``area`` was recorded fall back to the page images' sizes; None if neither is available."""
    values = [a for page_areas in z["areas"].values() for a in page_areas.values()]
    if not values:
        if corpus.image_loader is None:
            return None
        sizes: dict[str, tuple[int, int]] = {}
        for page_boxes in z["boxes"].values():
            for d, box in page_boxes.items():
                if d not in sizes:
                    sizes[d] = corpus.image(int(d)).size
                values.append(box_area_fraction(box, sizes[d]))
    return float(np.median(values)) if values else None


def rerank_from_crops(
    base_run: Run, crops: dict[str, dict[str, float]], k: int, weight: float
) -> Run:
    """The zoom run for (k, weight), from a base run and saved crop scores (no encoding)."""
    out: Run = {}
    for qid, page_crops in crops.items():
        scores = base_run[qid]
        top = ranked(scores)[:k]
        missing = [d for d in top if d not in page_crops]
        if missing:
            raise ValueError(
                f"query {qid}: no crop score for top-{k} pages {missing[:3]}; "
                "the saved run used a smaller k or a different base run"
            )
        out[qid] = combine_scores(scores, page_crops, weight, k)
    return out


def _sub_relevance(corpus: CorpusData, qids: Iterable[str]) -> dict[str, dict[str, int]]:
    rel = corpus.relevance()
    return {q: rel[q] for q in qids if q in rel}


# ---- grid ------------------------------------------------------------------------------------------
def zoom_grid(
    corpus: CorpusData,
    systems: Sequence[str],
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    ks: Sequence[int] = DEFAULT_KS,
    metric: str = "ndcg@10",
    seed: int = 0,
) -> list[dict]:
    """One row per (saved zoom run, k, weight): metrics on that run's queries and the paired
    test against the base run on the same queries. Cells with k above the run's k are skipped."""
    rows = []
    for system in systems:
        z = load_zoom_run(corpus.name, system)
        base_run = read_trec(results_dir(corpus.name, z["base_system"]) / "run.trec")
        qrels = _sub_relevance(corpus, z["crops"])
        _, base_pq = evaluate_run(qrels, base_run, DEFAULT_METRICS)
        area = median_crop_area(corpus, z)
        run_k = int(z["zoom"].get("k", max(ks)))
        for k in ks:
            if k > run_k:
                continue
            for w in weights:
                run = rerank_from_crops(base_run, z["crops"], k, w)
                means, pq = evaluate_run(qrels, run, DEFAULT_METRICS)
                cmp = compare_systems(base_pq, pq, metric, seed=seed)
                rows.append(
                    {
                        "corpus": corpus.name,
                        "source_run": system,
                        "base_system": z["base_system"],
                        "mode": z["zoom"].get("mode"),
                        "crop_strategy": z["zoom"].get("crop_strategy", "peak_window"),
                        "crop_retriever": z["crop_retriever"] or "",
                        "fraction": z["zoom"].get("fraction"),
                        "median_crop_area": None if area is None else round(area, 3),
                        "k": k,
                        "weight": w,
                        "n_queries": len(pq),
                        **{m: round(v, 4) for m, v in means.items()},
                        f"base_{metric}": round(cmp["mean_a"], 4),
                        "diff": round(cmp["mean_diff"], 4),
                        "ci_low": round(cmp["ci_low"], 4),
                        "ci_high": round(cmp["ci_high"], 4),
                        "p_value": round(cmp["p_value"], 4),
                    }
                )
    return rows


MAX_CROP_AREA = 0.5


def is_zoom(row: dict, max_crop_area: float = MAX_CROP_AREA) -> bool:
    """A setting zooms only if its crops are a real part of the page. Crops covering most of the
    page re-encode the page at the same resolution, so any gain there is noise, not zoom-in."""
    area = row.get("median_crop_area")
    return area in (None, "") or float(area) <= max_crop_area


def best_cell(
    rows: Sequence[dict],
    metric: str = "ndcg@10",
    mode: str = "attribution",
    max_crop_area: float = MAX_CROP_AREA,
) -> dict:
    """Highest ``metric`` among ``mode`` rows whose median crop covers at most ``max_crop_area`` of
    the page; ties go to the cheaper (smaller k), then smaller weight."""
    cands = [r for r in rows if r["mode"] == mode and is_zoom(r, max_crop_area)]
    if not cands:
        raise ValueError(f"no {mode} rows with median crop area <= {max_crop_area} in the grid")
    return max(cands, key=lambda r: (float(r[metric]), -int(r["k"]), -float(r["weight"])))


def materialize(corpus: CorpusData, system: str, k: int, weight: float) -> dict:
    """Save one grid cell of a saved zoom run as its own result folder (for compare / summarize)."""
    from vdrloc.pipeline import _save_retrieval, zoom_system_name

    z = load_zoom_run(corpus.name, system)
    base_run = read_trec(results_dir(corpus.name, z["base_system"]) / "run.trec")
    run = rerank_from_crops(base_run, z["crops"], k, weight)
    fields = {f: z["zoom"][f] for f in ZoomConfig.__dataclass_fields__ if f in z["zoom"]}
    zc = ZoomConfig(**{**fields, "k": k, "weight": weight})
    crop_cfg = {"name": z["crop_retriever"]} if z["crop_retriever"] else None
    name = zoom_system_name(z["base_system"], zc, crop_cfg)
    if name == system:  # the saved run already is this cell
        return read_json(results_dir(corpus.name, system) / "metrics.json")
    qids = list(z["crops"])
    sub = CorpusData(
        corpus.name,
        corpus.pages,
        {int(q): corpus.queries[int(q)] for q in qids},
        {int(q): corpus.qrels.get(int(q), []) for q in qids},
    )
    metrics = _save_retrieval(
        sub,
        name,
        run,
        {"base_system": z["base_system"], "derived_from": system, "zoom": asdict(zc)},
        {"type": "zoom", "derived_from": system, "zoom": asdict(zc), "crop_retriever": crop_cfg},
    )
    details = [
        {
            "query_id": int(q),
            "corpus_id": int(d),
            "base": base_run[q][d],
            "crop": z["crops"][q][d],
            "combined": run[q][d],
            "box": z["boxes"][q][d],
        }
        for q in qids
        for d in ranked(base_run[q])[:k]
    ]
    write_jsonl(details, results_dir(corpus.name, name) / "zoom_details.jsonl")
    return metrics


# ---- significance overall and by page type ---------------------------------------------------------
def zoom_report(
    corpus: CorpusData,
    baseline: str,
    systems: Sequence[str],
    groups: Sequence[str] = ("Table", "Chart"),
    field: str = "content_types",
    metric: str = "ndcg@10",
    seed: int = 0,
) -> list[dict]:
    """Paired test of each system vs. ``baseline``, on all queries both have and on each group
    (queries labelled with that content type). Saved next to ``vdrloc compare``'s output."""
    labels = query_groups(corpus, field)
    base = read_json(results_dir(corpus.name, baseline) / "per_query.json")
    rows = []
    for s in systems:
        other = read_json(results_dir(corpus.name, s) / "per_query.json")
        common = sorted(set(base) & set(other))
        for group in ("all", *groups):
            qids = common if group == "all" else [q for q in common if group in labels.get(q, [])]
            row = {
                "corpus": corpus.name,
                "system": s,
                "baseline": baseline,
                "group": group,
                "metric": metric,
                "n": len(qids),
            }
            if qids:
                cmp = compare_systems(
                    {q: base[q] for q in qids}, {q: other[q] for q in qids}, metric, seed=seed
                )
                row.update({k: round(v, 4) if isinstance(v, float) else v for k, v in cmp.items()})
            rows.append(row)
    write_json(rows, results_dir(corpus.name, "comparisons") / f"zoom_vs_{baseline}_{metric}.json")
    return rows


# ---- figure examples -------------------------------------------------------------------------------
def first_relevant_rank(scores: dict[str, float], rels: dict[str, int]) -> int | None:
    for i, d in enumerate(ranked(scores), start=1):
        if rels.get(d, 0) > 0:
            return i
    return None


def pick_examples(corpus: CorpusData, system: str, n: int = 3) -> list[dict]:
    """The ``n`` queries of a zoom run whose first relevant page moved up the most (ties: the
    higher final rank), each with the page, its crop box and the rank change."""
    out = results_dir(corpus.name, system)
    zoom_run = read_trec(out / "run.trec")
    z = load_zoom_run(corpus.name, system)
    base_run = read_trec(results_dir(corpus.name, z["base_system"]) / "run.trec")
    rel = corpus.relevance()
    cands = []
    for qid, scores in zoom_run.items():
        if qid not in rel or qid not in z["boxes"]:
            continue
        before = first_relevant_rank(base_run[qid], rel[qid])
        after = first_relevant_rank(scores, rel[qid])
        if before is None or after is None or after >= before:
            continue
        page = next(d for d in ranked(scores) if rel[qid].get(d, 0) > 0)
        if page not in z["boxes"][qid]:
            continue
        cands.append(
            {
                "query_id": int(qid),
                "corpus_id": int(page),
                "rank_before": before,
                "rank_after": after,
                "box": z["boxes"][qid][page],
            }
        )
    cands.sort(key=lambda c: (c["rank_after"] - c["rank_before"], c["rank_after"]))
    return cands[:n]
