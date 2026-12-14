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
    vdrloc table --corpora core --baseline bm25 --systems bm25 bge_m3 colpali colsmol colqwen2_5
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
    if args.markdown:
        _write_stats_markdown(rows, Path(args.markdown))
        print(f"\nwrote {args.markdown}")


def _write_stats_markdown(rows: list[dict], path: Path) -> None:
    """The report's data table: one row per corpus plus totals for core and for everything shown."""
    from vdrloc.data.corpora import CORPORA, SUBSETS

    def line(cells) -> str:
        return "| " + " | ".join(str(c) for c in cells) + " |"

    def total(label: str, rs: list[dict]) -> str:
        q = sum(r["queries"] for r in rs)
        return line(
            [
                f"**{label}**",
                "",
                f"{sum(r['pages'] for r in rs):,}",
                f"{q:,}",
                f"{sum(r['qrels'] for r in rs):,}",
                f"{sum(r['qrels_with_boxes'] for r in rs):,}",
                f"{sum(r['boxes'] for r in rs):,}",
                f"{sum(r['qrels'] for r in rs) / max(1, q):.2f}",
                "",
            ]
        )

    out = [
        line(
            [
                "Corpus",
                "Docs",
                "Pages",
                "English queries",
                "Relevant (query, page) pairs",
                "Pairs with boxes",
                "Boxes",
                "Relevant pages / query",
                "Main content types (pairs)",
            ]
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        info = CORPORA.get(r["corpus"])
        out.append(
            line(
                [
                    r["corpus"],
                    info.doc_language.upper() if info else "",
                    f"{r['pages']:,}",
                    f"{r['queries']:,}",
                    f"{r['qrels']:,}",
                    f"{r['qrels_with_boxes']:,}",
                    f"{r['boxes']:,}",
                    f"{r['relevant_pages_per_query']:.2f}",
                    r["top_content_types"].replace(":", " "),
                ]
            )
        )
    core = [r for r in rows if r["corpus"] in SUBSETS["core"]]
    if 0 < len(core) < len(rows):
        out.append(total("core", core))
    if len(rows) > 1:
        out.append(total("all shown", rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Dataset statistics (ViDoRe V3, public corpora, English queries)\n\n"
        "Generated by `vdrloc stats --corpora all --markdown results/summary/data_stats.md`.\n"
        "Pairs are (query, relevant page) with grade 1 or 2. Each query is also released in five "
        "other languages; those rows are not counted. Content types are labelled per pair and "
        "can be several per pair, so their counts can exceed the number of pairs.\n\n"
        + "\n".join(out)
        + "\n"
    )


def cmd_audit_boxes(args) -> None:
    """Check the human evidence boxes (bounds, corners, size) and draw a random sample to inspect."""
    from vdrloc.data.audit import audit_corpus, draw_sample
    from vdrloc.paths import figures_dir

    names = resolve_corpora(args.corpora)
    per_corpus = -(-args.figures // len(names)) if args.figures else 0  # ceil
    rows = []
    for name in names:
        corpus = _load(name)
        summary, _ = audit_corpus(corpus)
        rows.append(summary)
        if per_corpus:
            for p in draw_sample(corpus, per_corpus, figures_dir() / "box_check", seed=args.seed):
                log.info("figure: %s", p)
    _print_table(rows, list(rows[0]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _merge_csv(out / "box_audit.csv", rows, ("corpus",), replace=False)
    print(f"\nwrote {out / 'box_audit.csv'}")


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
        "crop_strategy": args.crop_strategy,
        "encode_batch": args.encode_batch,
        "seed": args.seed,
    }
    rows = [
        run_zoom(_load(n, max_queries=args.max_queries), cfg, zoom, args.base_system, crop_cfg)
        for n in resolve_corpora(args.corpora)
    ]
    _print_table(rows, ["corpus", "system", "ndcg@10", "recall@10", "mrr@10", "seconds_per_query"])


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def cmd_zoom_grid(args) -> None:
    """k x weight sweep of saved zoom runs (no GPU), and optionally save the best cell."""
    from vdrloc.paths import workspace
    from vdrloc.rerank.analysis import best_cell, materialize, zoom_grid
    from vdrloc.utils import read_json

    rows = []
    for n in resolve_corpora(args.corpora):
        # default: every zoom run that was encoded (not one saved by zoom-materialize)
        systems = args.systems or sorted(
            p.parent.name
            for p in (workspace() / "results" / n).glob("*__zoom_*/zoom_details.jsonl")
            if "derived_from" not in read_json(p.parent / "metrics.json")
        )
        # images load lazily; only the sizes of reranked pages are read (crop area of old runs)
        corpus = _load(n)
        grid = zoom_grid(corpus, systems, args.weights, args.ks)
        rows += grid
        if args.save_best and grid:
            best = best_cell(grid, max_crop_area=args.max_crop_area)
            materialize(corpus, best["source_run"], best["k"], best["weight"])
            print(
                f"{n}: best = {best['source_run']} k={best['k']} w={best['weight']} "
                f"nDCG@10 {best['ndcg@10']} (base {best['base_ndcg@10']}, p={best['p_value']})"
            )
    _print_table(
        rows,
        [
            "corpus",
            "mode",
            "crop_strategy",
            "fraction",
            "k",
            "weight",
            "ndcg@10",
            "diff",
            "p_value",
        ],
    )
    if rows and args.out:
        _write_csv(rows, Path(args.out))


def cmd_zoom_materialize(args) -> None:
    from vdrloc.rerank.analysis import materialize

    for n in resolve_corpora(args.corpora):
        m = materialize(_load(n, with_images=False), args.system, args.k, args.weight)
        print(f"{n}: {m['system']} nDCG@10 = {m['ndcg@10']:.4f}")


def cmd_zoom_report(args) -> None:
    from vdrloc.rerank.analysis import zoom_report

    rows = []
    for n in resolve_corpora(args.corpora):
        rows += zoom_report(
            _load(n, with_images=False), args.baseline, args.systems, args.groups, seed=args.seed
        )
    _print_table(
        rows,
        [
            "corpus",
            "system",
            "group",
            "n",
            "mean_a",
            "mean_b",
            "mean_diff",
            "ci_low",
            "ci_high",
            "p_value",
        ],
    )
    if rows and args.out:
        _write_csv(rows, Path(args.out))


def cmd_zoom_figure(args) -> None:
    from vdrloc.viz.zoom import zoom_figure

    corpus = _load(args.corpus)
    out, picks = zoom_figure(corpus, _cfg(args), args.system, args.n, args.out)
    for p in picks:
        print(f"q{p['query_id']} p{p['corpus_id']}: rank {p['rank_before']} -> {p['rank_after']}")
    print(f"Saved {out}")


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


def _merge_csv(path: Path, new_rows: list[dict], key: tuple[str, ...], replace: bool) -> int:
    """Write ``new_rows`` to ``path``, keeping existing rows whose key is not among them.

    Results are spread over several people's workspaces, so a summary written from one workspace
    must not drop the rows another member committed. Returns how many existing rows were kept.
    """
    old: list[dict] = []
    if path.exists() and not replace:
        with open(path, newline="") as f:
            old = list(csv.DictReader(f))

    def k(r: dict) -> tuple[str, ...]:
        return tuple(str(r.get(c, "")) for c in key)

    fresh = {k(r) for r in new_rows}
    kept = [r for r in old if k(r) not in fresh]
    rows = sorted(kept + new_rows, key=k)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return len(kept)


def cmd_summarize(args) -> None:
    """Collect metrics.json / localization_summary.json files into CSVs under results/summary/.

    Rows already in the CSVs for other (corpus, system) pairs are kept, so members can summarize
    from their own workspaces one after another. ``--replace`` rewrites the files from scratch.
    """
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
    for rows, fname, key in (
        (ret_rows, "retrieval.csv", ("corpus", "system")),
        (loc_rows, "localization.csv", ("corpus", "system", "heatmap")),
    ):
        if rows:
            kept = _merge_csv(out_dir / fname, rows, key, args.replace)
            print(
                f"wrote {out_dir / fname}: {len(rows)} rows from this workspace, "
                f"{kept} kept from the existing file"
            )


def cmd_table(args) -> None:
    """Main results table: systems x corpora, with significance markers against a baseline."""
    from vdrloc.eval.tables import results_table, write_tables

    names = resolve_corpora(args.corpora)
    rows = results_table(
        names, args.systems, args.baseline, args.metric, correction=args.correction
    )
    if not rows:
        sys.exit("No per_query.json found for these systems and corpora in $VDRLOC_HOME/results.")
    missing = [
        f"{c}/{s}"
        for c in names
        for s in args.systems
        if not any(r["corpus"] == c and r["system"] == s for r in rows)
    ]
    if missing:
        log.warning("not in this workspace (shown as '–'): %s", ", ".join(missing))
    paths = write_tables(rows, names, args.systems, args.out, args.name, 1.0 if args.raw else 100.0)
    print(paths["md"].read_text())
    print("wrote " + ", ".join(str(p) for p in paths.values()))


def cmd_rq1_report(args) -> None:
    from vdrloc.viz.rq1 import write_report

    for path in write_report(
        args.corpora, args.systems, Path(args.out), review_limit=args.review_limit
    ):
        print(f"wrote {path}")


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
        from vdrloc.eval.tables import render_markdown, results_table

        table = results_table(["synthetic"], ["bm25", "fake", "rrf_bm25+fake"], "bm25")
        md = render_markdown(table, ["synthetic"], ["bm25", "fake", "rrf_bm25+fake"])
        checks.append(("main results table builds", len(table) == 3 and "RRF(" in md))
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
    s.add_argument("--markdown", help="also write the table as Markdown to this file")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("audit-boxes", help="check the human evidence boxes; draw a sample")
    corpora(s)
    s.add_argument("--figures", type=int, default=0, help="pairs to draw, split over corpora")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results/summary")
    s.set_defaults(func=cmd_audit_boxes)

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
    s.add_argument("--crop-strategy", choices=["peak_window", "top_cells"], default="peak_window")
    s.add_argument("--encode-batch", type=int, default=4, help="crops encoded per batch")
    s.add_argument("--max-queries", type=int)
    s.set_defaults(func=cmd_zoom)

    s = sub.add_parser("zoom-grid", help="k x weight sweep of saved zoom runs, no GPU (RQ3)")
    corpora(s)
    s.add_argument("--systems", nargs="*", help="saved zoom runs (default: every one found)")
    s.add_argument("--weights", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    s.add_argument("--ks", nargs="+", type=int, default=[5, 10])
    s.add_argument("--save-best", action="store_true", help="save the best attribution cell")
    s.add_argument(
        "--max-crop-area",
        type=float,
        default=0.5,
        help="--save-best ignores settings whose median crop covers more of the page (no zoom)",
    )
    s.add_argument("--out", default="results/summary/zoom_dev_grid.csv")
    s.set_defaults(func=cmd_zoom_grid)

    s = sub.add_parser("zoom-materialize", help="save one (k, weight) of a saved zoom run")
    corpora(s)
    s.add_argument("--system", required=True)
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--weight", type=float, required=True)
    s.set_defaults(func=cmd_zoom_materialize)

    s = sub.add_parser("zoom-report", help="significance overall and on Table / Chart queries")
    corpora(s)
    s.add_argument("--baseline", required=True)
    s.add_argument("--systems", nargs="+", required=True)
    s.add_argument("--groups", nargs="*", default=["Table", "Chart"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results/summary/zoom_report.csv")
    s.set_defaults(func=cmd_zoom_report)

    s = sub.add_parser("zoom-figure", help="page, heatmap, crop and rank change for N examples")
    retriever(s)
    s.add_argument("--corpus", required=True)
    s.add_argument("--system", required=True, help="saved zoom run")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--out")
    s.set_defaults(func=cmd_zoom_figure)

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
    s.add_argument(
        "--replace", action="store_true", help="rewrite the CSVs instead of merging into them"
    )
    s.set_defaults(func=cmd_summarize)

    s = sub.add_parser(
        "table", help="main results table (systems x corpora) with significance markers"
    )
    corpora(s)
    s.add_argument("--systems", nargs="+", required=True, help="rows, in this order")
    s.add_argument("--baseline", required=True, help="system every other row is tested against")
    s.add_argument("--metric", default="ndcg@10")
    s.add_argument("--correction", choices=["holm", "none"], default="holm")
    s.add_argument("--out", default="results/summary")
    s.add_argument("--name", default="main_table", help="file name stem for .md / .tex / .csv")
    s.add_argument("--raw", action="store_true", help="print 0.771 instead of 77.1")
    s.set_defaults(func=cmd_table)

    s = sub.add_parser(
        "rq1-report", help="plot saved localization results and queue misses for review"
    )
    corpora(s)
    s.add_argument("--systems", nargs="+", required=True, help="saved retriever system names")
    s.add_argument("--out", default="results/summary")
    s.add_argument("--review-limit", type=int, default=100)
    s.set_defaults(func=cmd_rq1_report)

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
