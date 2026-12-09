"""End-to-end experiment steps. The CLI (``vdrloc ...``) is a thin wrapper around these functions.

Every step writes into ``$VDRLOC_HOME/results/<corpus>/<system>/``:

- ``run.trec``                 ranked pages per query (retrieval, fusion, zoom)
- ``metrics.json``             mean metrics + run metadata (timings, sizes, config)
- ``per_query.json``           per-query metrics (input to significance tests and breakdowns)
- ``config.yaml``              the exact config used
- ``localization_<m>.jsonl``   one row per (query, relevant page) for heatmap method / baseline m
- ``localization_summary.json``
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vdrloc.config import save_config
from vdrloc.data.corpora import CORPORA, resolve_corpora
from vdrloc.data.corpus import CorpusData
from vdrloc.eval.breakdown import breakdown, query_groups
from vdrloc.eval.retrieval_metrics import DEFAULT_METRICS, evaluate_run
from vdrloc.eval.significance import compare_systems
from vdrloc.localization.attribution import patch_attribution
from vdrloc.localization.baselines import (
    center_prior,
    idf_from_corpus,
    ocr_words,
    random_heatmap,
    word_match_heatmap,
)
from vdrloc.localization.geometry import peak_window
from vdrloc.localization.metrics import DEFAULT_FRACTIONS, localize_pair, summarize
from vdrloc.paths import embeddings_root, figures_dir, results_dir, slug
from vdrloc.retrieval.base import Run, read_trec, write_trec
from vdrloc.retrieval.cache import EmbeddingCache
from vdrloc.retrieval.factory import build_retriever
from vdrloc.retrieval.fusion import reciprocal_rank_fusion
from vdrloc.retrieval.late_interaction import LateInteractionRetriever
from vdrloc.utils import (
    batched,
    device_name,
    get_logger,
    peak_memory_gb,
    read_json,
    reset_peak_memory,
    write_json,
    write_jsonl,
)

log = get_logger(__name__)

CORE_PAGES = sum(CORPORA[name].pages for name in resolve_corpora(["core"]))


def _save_retrieval(
    corpus: CorpusData, name: str, run: Run, extra: dict[str, Any], cfg: dict | None = None
) -> dict:
    means, per_query = evaluate_run(corpus.relevance(), run, DEFAULT_METRICS)
    out = results_dir(corpus.name, name)
    write_trec(run, out / "run.trec", tag=name)
    by_content = breakdown(per_query, query_groups(corpus, "content_types"), "ndcg@10")
    by_qtype = breakdown(per_query, query_groups(corpus, "query_types"), "ndcg@10")
    metrics = {
        "system": name,
        "corpus": corpus.name,
        "n_queries": len(per_query),
        **means,
        **extra,
        "ndcg@10_by_content_type": by_content,
        "ndcg@10_by_query_type": by_qtype,
    }
    write_json(metrics, out / "metrics.json")
    write_json(per_query, out / "per_query.json")
    if cfg is not None:
        save_config(cfg, out / "config.yaml")
    log.info("%s on %s: nDCG@10 = %.4f  (results in %s)", name, corpus.name, means["ndcg@10"], out)
    return metrics


def _late_interaction(cfg: dict[str, Any], corpus_name: str, step: str):
    if cfg.get("type") not in ("late_interaction", "fake"):
        raise ValueError(
            f"{step} needs a late-interaction retriever (type: late_interaction), got {cfg.get('type')!r}"
        )
    return build_retriever(cfg, corpus_name)


# --------------------------------------------------------------------------------------------------
def run_retrieval(corpus: CorpusData, cfg: dict[str, Any], k: int = 100, use_cache: bool = True):
    """Index the corpus, search every query, evaluate, save. Returns ``(metrics, retriever)``."""
    retriever = build_retriever(cfg, corpus.name, use_cache=use_cache)
    t0 = time.perf_counter()
    retriever.index(corpus)
    t1 = time.perf_counter()
    run = retriever.search(corpus.query_list(), k=k)
    t2 = time.perf_counter()
    extra = {
        "index_seconds": round(t1 - t0, 2),
        "search_seconds": round(t2 - t1, 2),
        "n_pages": len(corpus.pages),
        "k": k,
    }
    cache = getattr(retriever, "cache", None)
    if cache is not None:
        extra["embedding_cache_mb"] = round(cache.size_bytes() / 2**20, 1)
    if isinstance(retriever, LateInteractionRetriever):
        extra.update(retriever.index_cost())
        extra.update(retriever.query_latency(corpus.query_list()))
    return _save_retrieval(corpus, retriever.name, run, extra, cfg), retriever


def run_bench(
    corpus: CorpusData, cfg: dict[str, Any], n_pages: int = 100, warmup: int = 1
) -> dict[str, Any]:
    """Time page encoding on ``n_pages`` pages spread evenly over the corpus.

    Nothing is written to the embedding cache and no run or ``metrics.json`` is touched, so this is
    safe to repeat on a new GPU. ``warmup`` batches are encoded first and not timed.
    """
    if cfg.get("type") not in ("late_interaction", "fake"):
        raise ValueError(f"bench needs a late-interaction retriever, got {cfg.get('type')!r}")
    if n_pages < 1:
        raise ValueError("n_pages must be at least 1")
    retriever = build_retriever(cfg, corpus.name, use_cache=False)
    encoder, batch = retriever.encoder, retriever.encode_batch
    ids = sorted(corpus.pages)
    n = min(n_pages, len(ids))
    sample = [ids[i * len(ids) // n] for i in range(n)]
    for _ in range(warmup):
        encoder.encode_images([corpus.image(i) for i in sample[:batch]])
    device = torch.device(getattr(encoder, "device", "cpu"))
    reset_peak_memory(device)

    embs = []
    t0 = time.perf_counter()
    for mini in batched(sample, batch):
        embs.extend(encoder.encode_images([corpus.image(i) for i in mini]))
    seconds = time.perf_counter() - t0

    # What the cache stores per page: float16 token vectors plus the int32 grid.
    n_bytes = sum(2 * e.embeddings.numel() + 4 * e.grid_index.numel() for e in embs)
    peak = peak_memory_gb(device)
    result = {
        "system": retriever.name,
        "corpus": corpus.name,
        "pages": n,
        "encode_batch": batch,
        "low_vram": bool(getattr(encoder, "low_vram", False)),
        "device": device_name(device),
        "dtype": str(getattr(encoder, "dtype", "n/a")).removeprefix("torch."),
        "seconds": round(seconds, 2),
        "pages_per_second": round(n / seconds, 4),
        "seconds_per_page": round(seconds / n, 4),
        "tokens_per_page": round(sum(e.embeddings.shape[0] for e in embs) / n, 1),
        "embedding_mb_per_page": round(n_bytes / n / 2**20, 4),
        "embedding_gb_core": round(n_bytes / n * CORE_PAGES / 2**30, 3),
        "hours_core": round(seconds / n * CORE_PAGES / 3600, 2),
        "peak_device_memory_gb": None if peak is None else round(peak, 2),
    }
    out = results_dir(corpus.name, retriever.name)
    write_json(result, out / f"bench_{slug(result['device'])}.json")
    return result


def check_cache(corpus_name: str, system: str) -> dict[str, Any]:
    """Verify one embedding cache before handing it over: complete, finite, one precision.

    Reads only the cache files, so it needs neither the model nor the dataset. ``expected_pages`` is
    ``None`` for corpora outside the registry (the synthetic one).
    """
    root = embeddings_root() / slug(system) / corpus_name
    info = CORPORA.get(corpus_name)
    row: dict[str, Any] = {
        "system": system,
        "corpus": corpus_name,
        "pages": 0,
        "expected_pages": info.pages if info else None,
        "bad_pages": 0,
        "bad_queries": 0,
        "dtype": "",
        "device": "",
        "ok": False,
    }
    if not (root / "manifest.json").exists():
        return row
    cache = EmbeddingCache(root)
    shards = cache.shard_info()
    for shard in shards:  # one shard at a time keeps memory low
        pages = cache.load(shard["ids"])
        row["bad_pages"] += sum(
            not bool(torch.isfinite(p.embeddings).all()) for p in pages.values()
        )
    row["pages"] = len(cache.ids())
    row["bad_queries"] = sum(
        not bool(torch.isfinite(v).all()) for v in cache.load_queries().values()
    )
    for key in ("dtype", "device"):
        row[key] = ", ".join(sorted({str(s[key]) for s in shards if key in s}))
    complete = row["expected_pages"] is None or row["pages"] == row["expected_pages"]
    row["ok"] = bool(
        row["pages"]
        and complete
        and not row["bad_pages"]
        and not row["bad_queries"]
        and "," not in row["dtype"]
    )
    return row


def run_fusion(
    corpus: CorpusData,
    systems: Sequence[str],
    name: str | None = None,
    rrf_k: int = 60,
    k: int = 100,
) -> dict:
    runs = [read_trec(results_dir(corpus.name, s) / "run.trec") for s in systems]
    fused = reciprocal_rank_fusion(runs, k=rrf_k, top_k=k)
    name = name or "rrf_" + "+".join(systems)
    return _save_retrieval(
        corpus,
        name,
        fused,
        {"fused": list(systems), "rrf_k": rrf_k},
        {"type": "rrf", "systems": list(systems), "rrf_k": rrf_k},
    )


def compare(
    corpus_name: str, systems: Sequence[str], baseline: str, metric: str = "ndcg@10", seed: int = 0
) -> list[dict]:
    """Paired randomization test of every system against ``baseline`` on one corpus."""
    base = read_json(results_dir(corpus_name, baseline) / "per_query.json")
    rows = []
    for s in systems:
        other = read_json(results_dir(corpus_name, s) / "per_query.json")
        rows.append(
            {
                "corpus": corpus_name,
                "system": s,
                "baseline": baseline,
                "metric": metric,
                **compare_systems(base, other, metric, seed=seed),
            }
        )
    write_json(rows, results_dir(corpus_name, "comparisons") / f"vs_{baseline}_{metric}.json")
    return rows


# --------------------------------------------------------------------------------------------------
def run_localization(
    corpus: CorpusData,
    cfg: dict[str, Any],
    methods: Sequence[str] = ("argmax", "max"),
    baselines: Sequence[str] = ("center", "random"),
    fractions: Sequence[float | str] = DEFAULT_FRACTIONS,
    max_pairs: int | None = None,
    overlays: int = 0,
    seed: int = 0,
) -> dict:
    """Score heatmaps of a late-interaction retriever against the human evidence boxes (RQ1).

    Only pages that are relevant *and* have boxes are used. Only those pages need embeddings, so
    this runs even before the whole corpus has been encoded.
    """
    pairs = [(qid, qr) for qid in sorted(corpus.qrels) for qr in corpus.qrels[qid] if qr.boxes]
    if max_pairs is not None:
        pairs = pairs[:max_pairs]
    retriever = _late_interaction(cfg, corpus.name, "localize")
    retriever.index(corpus, page_ids=sorted({qr.corpus_id for _, qr in pairs}))
    q_embs = retriever.query_embeddings(
        [corpus.queries[q] for q in sorted({qid for qid, _ in pairs})]
    )
    rng = np.random.default_rng(seed)
    idf = (
        idf_from_corpus([p.markdown for p in corpus.pages.values()]) if "ocr" in baselines else None
    )

    rows: dict[str, list[dict]] = defaultdict(list)
    out_dir = results_dir(corpus.name, retriever.name)
    out_of_page = 0
    ocr_cache: dict[int, list] = {}  # a page relevant to several queries is OCR'd once
    for n, (qid, qrel) in enumerate(pairs):
        page = retriever.page_embedding(qrel.corpus_id)
        width, height = page.image_size
        out_of_page += sum(b.x2 > width + 2 or b.y2 > height + 2 for b in qrel.boxes)
        ny, nx = page.grid_shape
        base = {
            "query_id": qid,
            "corpus_id": qrel.corpus_id,
            "content_types": list(qrel.content_types),
            "score_grade": qrel.score,
            "grid": [ny, nx],
        }
        heats = {}
        for m in methods:
            attr = patch_attribution(q_embs[qid], page, m)
            heats[m] = attr.heatmap
            rows[m].append(
                {
                    **base,
                    "maxsim": attr.score,
                    "spatial_share": attr.spatial_share,
                    **localize_pair(attr.heatmap, qrel, width, height, fractions),
                }
            )
        for b in baselines:
            if b == "center":
                heat = center_prior(ny, nx)
            elif b == "random":
                heat = random_heatmap(ny, nx, rng)
            elif b == "ocr":
                if qrel.corpus_id not in ocr_cache:
                    ocr_cache[qrel.corpus_id] = ocr_words(corpus.image(qrel.corpus_id))
                words = ocr_cache[qrel.corpus_id]
                heat = word_match_heatmap(
                    corpus.queries[qid].text, words, ny, nx, width, height, idf
                )
            else:
                raise ValueError(f"unknown baseline {b!r}")
            rows[f"baseline_{b}"].append(
                {**base, **localize_pair(heat, qrel, width, height, fractions)}
            )
        if n < overlays and methods:
            from vdrloc.viz.overlay import overlay_heatmap

            heat = heats[methods[0]]
            box = peak_window(heat, width, height, 0.1)  # the crop zoom-in would use
            overlay_heatmap(
                corpus.image(qrel.corpus_id),
                heat,
                qrel.boxes,
                figures_dir() / corpus.name / retriever.name / f"q{qid}_p{qrel.corpus_id}.png",
                title=corpus.queries[qid].text,
                pred_box=box,
            )
    if out_of_page:
        log.warning(
            "%d evidence boxes extend past the page; check image size vs. box coordinates",
            out_of_page,
        )

    summary: dict[str, Any] = {"system": retriever.name, "corpus": corpus.name, "pairs": len(pairs)}
    for key, rs in rows.items():
        write_jsonl(rs, out_dir / f"localization_{key}.jsonl")
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            for t in r["content_types"] or ["(none)"]:
                by_type[t].append(r)
        summary[key] = {
            "all": summarize(rs),
            "by_content_type": {t: summarize(v) for t, v in by_type.items()},
        }
    write_json(summary, out_dir / "localization_summary.json")
    return summary


# --------------------------------------------------------------------------------------------------
def zoom_system_name(base_system: str, zc, crop_cfg: dict[str, Any] | None = None) -> str:
    """Result folder name of a zoom run. Defaults leave the name as before; other crop strategies
    and crop encoders get a suffix so grid runs do not overwrite each other."""
    name = f"{base_system}__zoom_{zc.mode}_k{zc.k}_f{zc.fraction:g}_w{zc.weight:g}"
    if zc.crop_strategy != "peak_window" and zc.mode != "full":
        name += f"_{zc.crop_strategy}"
    if crop_cfg:
        name += f"_crop-{crop_cfg.get('name', 'custom')}"
    return name


# Config keys that decide which weights are loaded and how; max_num_visual_tokens only changes the
# processor (how many visual tokens a page is cut into).
_MODEL_KEYS = {
    "type": None,
    "family": None,
    "checkpoint": None,
    "dtype": "auto",
    "device": "auto",
    "low_vram": False,
}


def _same_model(a: dict[str, Any], b: dict[str, Any]) -> bool:
    from vdrloc.retrieval.colpali import DEFAULT_CHECKPOINTS

    def key(cfg):
        out = {k: cfg.get(k, default) for k, default in _MODEL_KEYS.items()}
        out["checkpoint"] = out["checkpoint"] or DEFAULT_CHECKPOINTS.get(out["family"])
        return out

    return a.get("type") == "late_interaction" and key(a) == key(b)


def _crop_encoder(encoder, cfg: dict[str, Any], crop_cfg: dict[str, Any] | None, corpus_name: str):
    """Encoder for the crops. A crop config that differs from ``cfg`` only in
    ``max_num_visual_tokens`` (e.g. ``colqwen2_5_hires``) reuses the loaded model with another
    processor instead of loading a second copy of the same weights, so the full-page control fits
    on a 16 GB GPU. The embeddings are the same either way."""
    if not crop_cfg:
        return None
    if hasattr(encoder, "with_processor") and _same_model(cfg, crop_cfg):
        log.info("crop encoder %s shares the loaded model's weights", crop_cfg.get("name"))
        return encoder.with_processor(crop_cfg.get("max_num_visual_tokens"), crop_cfg.get("name"))
    return build_retriever(crop_cfg, corpus_name, use_cache=False).encoder


def run_zoom(
    corpus: CorpusData,
    cfg: dict[str, Any],
    zoom: dict[str, Any],
    base_system: str | None = None,
    crop_cfg: dict[str, Any] | None = None,
    max_queries: int | None = None,
) -> dict:
    """Zoom-in rerank a late-interaction run (RQ3). ``zoom`` holds :class:`ZoomConfig` fields."""
    from vdrloc.rerank.zoom import ZoomConfig, ZoomReranker

    zc = ZoomConfig(**zoom)
    retriever = _late_interaction(cfg, corpus.name, "zoom")
    base_system = base_system or retriever.name
    base_run = read_trec(results_dir(corpus.name, base_system) / "run.trec")
    # The base run may cover more queries than were loaded (e.g. `vdrloc zoom --max-queries 50`
    # on a full retrieval run): rerank only the loaded ones.
    base_run = {q: s for q, s in base_run.items() if int(q) in corpus.queries}
    if max_queries is not None:
        base_run = {q: base_run[q] for q in sorted(base_run, key=int)[:max_queries]}
    top_pages = sorted(
        {
            int(d)
            for scores in base_run.values()
            for d in sorted(scores, key=lambda x: -scores[x])[: zc.k]
        }
    )
    retriever.index(corpus, page_ids=top_pages)
    queries = [corpus.queries[int(q)] for q in base_run]
    q_embs = retriever.query_embeddings(queries)
    crop_encoder = _crop_encoder(retriever.encoder, cfg, crop_cfg, corpus.name)
    reranker = ZoomReranker(
        retriever.encoder, retriever.page_embedding, corpus.image, zc, crop_encoder
    )
    t0 = time.perf_counter()
    new_run, details = reranker.rerank(base_run, q_embs)
    rerank_seconds = time.perf_counter() - t0
    cost = {
        "rerank_seconds": round(rerank_seconds, 2),
        "seconds_per_query": round(rerank_seconds / max(1, len(base_run)), 3),
        "extra_encodings_per_query": round(len(details) / max(1, len(base_run)), 2),
    }

    name = zoom_system_name(base_system, zc, crop_cfg)
    sub = CorpusData(
        corpus.name,
        corpus.pages,
        {q.query_id: q for q in queries},
        {q.query_id: corpus.qrels.get(q.query_id, []) for q in queries},
    )
    metrics = _save_retrieval(
        sub,
        name,
        new_run,
        {"base_system": base_system, **cost, "zoom": reranker.config_dict()},
        {
            "type": "zoom",
            "retriever": cfg,
            "zoom": reranker.config_dict(),
            "crop_retriever": crop_cfg,
        },
    )
    write_jsonl(details, results_dir(corpus.name, name) / "zoom_details.jsonl")
    return metrics
