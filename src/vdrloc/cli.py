"""Command-line interface: ``vdrloc <command> --help`` for details.

Examples::

    vdrloc smoke                                             # offline end-to-end check (CPU, seconds)
    vdrloc stats --corpora core                              # dataset statistics
    vdrloc retrieve --corpora core --retriever configs/retrievers/bm25.yaml
    vdrloc retrieve --corpora dev --retriever configs/retrievers/colsmol.yaml --set encode_batch=8
    vdrloc bench --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --pages 100
    vdrloc fuse --corpora core --systems bm25 colqwen2_5
    vdrloc compare --corpora core --baseline bm25 --systems bge_m3 colqwen2_5 rrf_bm25+colqwen2_5
    vdrloc localize --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --overlays 20
    vdrloc zoom --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --weight 0.5 --mode random
    vdrloc summarize --corpora core
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import tempfile
from pathlib import Path

from vdrloc.config import load_config
from vdrloc.data.corpora import resolve_corpora
from vdrloc.utils import get_logger, seed_everything

log = get_logger("vdrloc")


def _load(name: str, with_images: bool = True, max_queries: int | None = None):
    from vdrloc.data import load_corpus

    return load_corpus(name, with_images=with_images, max_queries=max_queries)


def _cfg(args) -> dict:
    return load_config(args.retriever, args.set or [])


def _print_table(rows: list[dict], cols: list[str]) -> None:
    if not rows:
        return
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    print(" | ".join(c.ljust(widths[c]) for c in cols))
    print("-|-".join("-" * widths[c] for c in cols))
    for r in rows:
        print(" | ".join(_fmt(r.get(c)).ljust(widths[c]) for c in cols))


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return "" if v is None else str(v)


# ---- commands ---------------------------------------------------------------------------------
def cmd_stats(args) -> None:
    rows = []
    for name in resolve_corpora(args.corpora):
        s = _load(name, with_images=False).summary()
        rows.append(
            {k: v for k, v in s.items() if not isinstance(v, dict)}
            | {
                "top_content_types": ", ".join(
                    f"{k}:{v}" for k, v in list(s["content_types"].items())[:4]
                )
            }
        )
    _print_table(
        rows,
        [
            "corpus",
            "pages",
            "queries",
            "qrels",
            "qrels_with_boxes",
            "boxes",
            "relevant_pages_per_query",
            "top_content_types",
        ],
    )


def cmd_download(args) -> None:
    for name in resolve_corpora(args.corpora):
        corpus = _load(name, with_images=True)
        first = min(corpus.pages)
        size = corpus.image(first).size
        print(
            f"{name}: {len(corpus.pages)} pages, {len(corpus.queries)} queries, first page {size[0]}x{size[1]} px"
        )


def cmd_retrieve(args) -> None:
    from vdrloc.pipeline import run_retrieval

    cfg = _cfg(args)
    rows = []
    for name in resolve_corpora(args.corpora):
        corpus = _load(
            name,
            with_images=cfg.get("type") in ("late_interaction", "fake"),
            max_queries=args.max_queries,
        )
        # Keep the metrics only: holding on to the retriever would keep its model on the GPU while
        # the next corpus loads a second copy.
        rows.append(run_retrieval(corpus, cfg, k=args.k)[0])
        gc.collect()
    _print_table(
        rows, ["corpus", "system", "n_queries", "ndcg@10", "recall@10", "mrr@10", "index_seconds"]
    )


def cmd_bench(args) -> None:
    from vdrloc.pipeline import run_bench

    cfg = _cfg(args)
    rows = [run_bench(_load(n), cfg, args.pages) for n in resolve_corpora(args.corpora)]
    _print_table(
        rows,
        [
            "corpus",
            "system",
            "device",
            "pages",
            "pages_per_second",
            "embedding_mb_per_page",
            "peak_device_memory_gb",
            "embedding_gb_core",
            "hours_core",
        ],
    )


def cmd_check_cache(args) -> None:
    from vdrloc.pipeline import check_cache

    rows = [check_cache(c, s) for s in args.systems for c in resolve_corpora(args.corpora)]
    _print_table(
        [r | {"ok": "PASS" if r["ok"] else "FAIL"} for r in rows],
        [
            "system",
            "corpus",
            "pages",
            "expected_pages",
            "bad_pages",
            "bad_queries",
            "dtype",
            "device",
            "ok",
        ],
    )
    if not all(r["ok"] for r in rows):
        sys.exit(1)


def cmd_fuse(args) -> None:
    from vdrloc.pipeline import run_fusion

    rows = [
        run_fusion(_load(n, with_images=False), args.systems, args.name, args.rrf_k)
        for n in resolve_corpora(args.corpora)
    ]
    _print_table(rows, ["corpus", "system", "ndcg@10", "recall@10", "mrr@10"])


def cmd_compare(args) -> None:
    from vdrloc.pipeline import compare

    rows = []
    for name in resolve_corpora(args.corpora):
        rows += compare(name, args.systems, args.baseline, args.metric)
    _print_table(
        rows,
        [
            "corpus",
            "system",
            "baseline",
            "mean_a",
            "mean_b",
            "mean_diff",
            "ci_low",
            "ci_high",
            "p_value",
        ],
    )


def cmd_localize(args) -> None:
    from vdrloc.pipeline import run_localization

    cfg = _cfg(args)
    rows = []
    for name in resolve_corpora(args.corpora):
        corpus = _load(name, max_queries=args.max_queries)
        summary = run_localization(
            corpus,
            cfg,
            methods=args.methods,
            baselines=args.baselines,
            max_pairs=args.max_pairs,
            overlays=args.overlays,
            seed=args.seed,
        )
        for key in [*args.methods, *(f"baseline_{b}" for b in args.baselines)]:
            rows.append({"corpus": name, "heatmap": key, **summary[key]["all"]})
    _print_table(
        rows,
        ["corpus", "heatmap", "n", "pointing", "dice@0.05", "dice@0.1", "dice@0.2", "dice@oracle"],
    )


def cmd_zoom(args) -> None:
    from vdrloc.pipeline import run_zoom

    cfg = _cfg(args)
    crop_cfg = load_config(args.crop_retriever, []) if args.crop_retriever else None
    zoom = {
        "k": args.k,
        "fraction": args.fraction,
        "weight": args.weight,
        "mode": args.mode,
        "pad": args.pad,
        "min_side": args.min_side,
        "method": args.method,
        "seed": args.seed,
    }
    rows = [
        run_zoom(_load(n, max_queries=args.max_queries), cfg, zoom, args.base_system, crop_cfg)
        for n in resolve_corpora(args.corpora)
    ]
    _print_table(rows, ["corpus", "system", "ndcg@10", "recall@10", "mrr@10"])


def cmd_overlay(args) -> None:
    from vdrloc.localization.attribution import patch_attribution
    from vdrloc.paths import figures_dir
    from vdrloc.retrieval.factory import build_retriever
    from vdrloc.viz.overlay import overlay_heatmap

    cfg = _cfg(args)
    corpus = _load(args.corpus)
    retriever = build_retriever(cfg, corpus.name)
    retriever.index(corpus, page_ids=[args.corpus_id])
    query = corpus.queries[args.query_id]
    q = retriever.query_embeddings([query])[args.query_id]
    attr = patch_attribution(q, retriever.page_embedding(args.corpus_id), args.method)
    qrel = corpus.qrel(args.query_id, args.corpus_id)
    out = (
        figures_dir()
        / corpus.name
        / retriever.name
        / f"q{args.query_id}_p{args.corpus_id}_{args.method}.png"
    )
    overlay_heatmap(
        corpus.image(args.corpus_id),
        attr.heatmap,
        qrel.boxes if qrel else [],
        out,
        title=query.text,
    )
    print(
        f"MaxSim {attr.score:.3f}, spatial share {attr.spatial_share:.2f}, relevant={qrel is not None}\nSaved {out}"
    )


def cmd_summarize(args) -> None:
    """Collect metrics.json / localization_summary.json files into CSVs under results/summary/."""
    from vdrloc.paths import workspace
    from vdrloc.utils import read_json

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ret_rows, loc_rows = [], []
    for name in resolve_corpora(args.corpora):
        root = workspace() / "results" / name
        for f in sorted(root.glob("*/metrics.json")):
            m = read_json(f)
            ret_rows.append({k: v for k, v in m.items() if not isinstance(v, (dict, list))})
        for f in sorted(root.glob("*/localization_summary.json")):
            s = read_json(f)
            for key, v in s.items():
                if isinstance(v, dict) and "all" in v:
                    loc_rows.append(
                        {"corpus": name, "system": s["system"], "heatmap": key, **v["all"]}
                    )
    for rows, fname in ((ret_rows, "retrieval.csv"), (loc_rows, "localization.csv")):
        if rows:
            cols = list(dict.fromkeys(c for r in rows for c in r))
            with open(out_dir / fname, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            print(f"wrote {out_dir / fname} ({len(rows)} rows)")


def cmd_smoke(args) -> None:
    """Run every pipeline stage on the synthetic corpus with the fake encoder and check the results."""
    from vdrloc.data.synthetic import make_synthetic_corpus
    from vdrloc.pipeline import compare, run_fusion, run_localization, run_retrieval, run_zoom

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["VDRLOC_HOME"] = args.workspace or tmp
        corpus = make_synthetic_corpus()
        fake = {"name": "fake", "type": "fake", "grid": [16, 12], "dim": 64}
        checks = []
        m_fake, _ = run_retrieval(corpus, fake, k=5)
        checks.append(("fake retriever nDCG@10 == 1", m_fake["ndcg@10"] > 0.99))
        m_bm25, _ = run_retrieval(corpus, {"name": "bm25", "type": "bm25"}, k=5)
        checks.append(("bm25 nDCG@10 == 1", m_bm25["ndcg@10"] > 0.99))
        fused = run_fusion(corpus, ["bm25", "fake"])
        checks.append(("RRF nDCG@10 == 1", fused["ndcg@10"] > 0.99))
        comp = compare("synthetic", ["fake"], "bm25")
        checks.append(("compare runs", comp[0]["p_value"] == 1.0))
        loc = run_localization(corpus, fake, overlays=1)
        checks.append(("argmax pointing == 1", loc["argmax"]["all"]["pointing"] > 0.99))
        checks.append(
            (
                "argmax beats center prior (Dice@oracle)",
                loc["argmax"]["all"]["dice@oracle"] > loc["baseline_center"]["all"]["dice@oracle"],
            )
        )
        for mode in ("attribution", "random", "full"):
            z = run_zoom(corpus, fake, {"k": 3, "weight": 0.5, "mode": mode})
            checks.append((f"zoom ({mode}) runs", z["n_queries"] == len(corpus.queries)))
        print()
        _print_table(
            [{"check": c, "ok": "PASS" if ok else "FAIL"} for c, ok in checks], ["check", "ok"]
        )
        if not all(ok for _, ok in checks):
            sys.exit(1)
        print("\nSmoke test passed: the pipeline works end to end on this machine.")


def cmd_train_lora(args) -> None:
    from vdrloc.train.lora import train_from_config

    train_from_config(load_config(args.config, args.set or []))


# ---- parser -----------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vdrloc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    def corpora(sp):
        sp.add_argument(
            "--corpora",
            nargs="+",
            default=["dev"],
            help="corpus or subset names: dev, core, extension, all, ...",
        )

    def retriever(sp, required=True):
        sp.add_argument(
            "--retriever", required=required, help="retriever YAML in configs/retrievers/"
        )
        sp.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config values")
        sp.add_argument("--seed", type=int, default=0, help="seed for random baselines / crops")

    s = sub.add_parser("stats", help="dataset statistics")
    corpora(s)
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("download", help="download corpora (with page images) into the HF cache")
    corpora(s)
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("retrieve", help="index + search + evaluate")
    corpora(s)
    retriever(s)
    s.add_argument("--k", type=int, default=100)
    s.add_argument("--max-queries", type=int, help="debug: first N queries only")
    s.set_defaults(func=cmd_retrieve)

    s = sub.add_parser("bench", help="time page encoding on a sample of pages (cost numbers)")
    corpora(s)
    retriever(s)
    s.add_argument("--pages", type=int, default=100, help="pages to time")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser(
        "check-cache", help="verify embedding caches (complete, no NaN, one dtype) before sharing"
    )
    corpora(s)
    s.add_argument("--systems", nargs="+", required=True)
    s.set_defaults(func=cmd_check_cache)

    s = sub.add_parser("fuse", help="reciprocal rank fusion of saved runs")
    corpora(s)
    s.add_argument("--systems", nargs="+", required=True)
    s.add_argument("--name")
    s.add_argument("--rrf-k", type=int, default=60)
    s.set_defaults(func=cmd_fuse)

    s = sub.add_parser("compare", help="paired randomization tests against a baseline")
    corpora(s)
    s.add_argument("--systems", nargs="+", required=True)
    s.add_argument("--baseline", required=True)
    s.add_argument("--metric", default="ndcg@10")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("localize", help="score retriever heatmaps against evidence boxes (RQ1)")
    corpora(s)
    retriever(s)
    s.add_argument("--methods", nargs="+", default=["argmax", "max"])
    s.add_argument("--baselines", nargs="*", default=["center", "random"], help="center random ocr")
    s.add_argument("--max-pairs", type=int)
    s.add_argument("--max-queries", type=int)
    s.add_argument(
        "--overlays", type=int, default=0, help="save overlay figures for the first N pairs"
    )
    s.set_defaults(func=cmd_localize)

    s = sub.add_parser("zoom", help="zoom-in reranking (RQ3)")
    corpora(s)
    retriever(s)
    s.add_argument(
        "--crop-retriever", help="config used to encode crops (default: same as --retriever)"
    )
    s.add_argument("--base-system", help="saved run to rerank (default: the retriever's own run)")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--fraction", type=float, default=0.1)
    s.add_argument("--weight", type=float, default=0.5)
    s.add_argument("--pad", type=float, default=0.05)
    s.add_argument("--min-side", type=float, default=0.25)
    s.add_argument("--mode", choices=["attribution", "random", "full"], default="attribution")
    s.add_argument("--method", default="argmax")
    s.add_argument("--max-queries", type=int)
    s.set_defaults(func=cmd_zoom)

    s = sub.add_parser("overlay", help="draw one heatmap with its evidence boxes")
    retriever(s)
    s.add_argument("--corpus", required=True)
    s.add_argument("--query-id", type=int, required=True)
    s.add_argument("--corpus-id", type=int, required=True)
    s.add_argument("--method", default="argmax")
    s.set_defaults(func=cmd_overlay)

    s = sub.add_parser(
        "summarize", help="collect results into results/summary/*.csv (commit these)"
    )
    corpora(s)
    s.add_argument("--out", default="results/summary")
    s.set_defaults(func=cmd_summarize)

    s = sub.add_parser("smoke", help="offline end-to-end check on a synthetic corpus")
    s.add_argument("--workspace", help="keep outputs here instead of a temp folder")
    s.set_defaults(func=cmd_smoke)

    s = sub.add_parser(
        "train-lora", help="LoRA fine-tune a ColSmol/ColQwen retriever (stretch goal)"
    )
    s.add_argument("--config", required=True)
    s.add_argument("--set", nargs="*", metavar="KEY=VALUE")
    s.set_defaults(func=cmd_train_lora)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    seed_everything(getattr(args, "seed", 0))
    args.func(args)


if __name__ == "__main__":
    main()
