# Architecture

How the `vdrloc` package is put together: the data it works on, the modules, how one experiment
flows through them, and where to add something new. For the commands themselves see
[EXPERIMENTS.md](EXPERIMENTS.md); for why things are the way they are, [DECISIONS.md](DECISIONS.md).

## Design in four rules

1. **One package, one command per step.** Every experiment step is a function in
   [`pipeline.py`](../src/vdrloc/pipeline.py) and a `vdrloc` subcommand in
   [`cli.py`](../src/vdrloc/cli.py). Notebooks and scripts call these, never copies of them.
2. **Encode once, analyse many times.** Page and query embeddings are the only GPU-heavy product.
   They go into a disk cache ([`retrieval/cache.py`](../src/vdrloc/retrieval/cache.py)) that
   survives Colab disconnects and can be shared read-only. Ranking, fusion, heatmaps, localization
   metrics and zoom analysis all read the cache. With `--set cache_only=true` no model is loaded.
3. **Configs, not code edits.** Each retriever is a YAML file in
   [`configs/retrievers/`](../configs/retrievers); any key can be overridden from the command line
   (`--set dtype=float32`). The config is saved next to every run.
4. **Big files outside the repo.** Embeddings, run files and per-query results live under
   `$VDRLOC_HOME` (default `./workspace`). Only small summaries are committed, in
   [`results/summary/`](../results/summary/README.md).

## Data model

[`data/schema.py`](../src/vdrloc/data/schema.py) defines plain dataclasses that every other module
uses:

| Type | Holds |
|---|---|
| `Page` | `corpus_id`, `doc_id`, page number, extracted Markdown (the image is loaded lazily) |
| `Query` | English text, query types, query format, content types |
| `Qrel` | one relevant (query, page) pair: graded `score` (1 = critically relevant, 2 = fully relevant) and its `EvidenceBox` list |
| `EvidenceBox` | one annotator's box in original page pixels (`x1, y1, x2, y2`, annotator id) |

[`data/vidore.py`](../src/vdrloc/data/vidore.py) builds a `CorpusData`
([`data/corpus.py`](../src/vdrloc/data/corpus.py): pages, queries, qrels and a lazy `image(corpus_id)`) from the Hugging Face release, keeping English queries only. The registry in
[`data/corpora.py`](../src/vdrloc/data/corpora.py) names the corpora and the subsets `dev`
(computer_science), `core_test` (hr, pharmaceuticals, finance_en) and `core` (all four).
[`data/synthetic.py`](../src/vdrloc/data/synthetic.py) renders a tiny corpus with known answers for
tests and `vdrloc smoke`.

## Modules

```mermaid
flowchart LR
    subgraph data[vdrloc.data]
        V[vidore.py<br/>load_corpus] --- S[schema.py<br/>Page · Query · Qrel · EvidenceBox]
        A[audit.py<br/>box audit]
    end
    subgraph retrieval[vdrloc.retrieval]
        FAC[factory.py<br/>build_retriever] --> B25[bm25.py]
        FAC --> DT[dense_text.py<br/>BGE-M3]
        FAC --> LI[late_interaction.py<br/>MaxSim · PageEmbedding]
        LI --> CP[colpali.py<br/>ColPali · ColQwen2.5 · ColSmol]
        LI --> CA[cache.py<br/>EmbeddingCache]
        FU[fusion.py<br/>RRF]
    end
    subgraph loc[vdrloc.localization]
        AT[attribution.py<br/>heatmaps] --> GE[geometry.py<br/>cells ↔ pixels]
        ME[metrics.py<br/>pointing · Dice] --> GE
        BL[baselines.py<br/>centre · random · OCR]
    end
    subgraph rr[vdrloc.rerank]
        ZO[zoom.py<br/>ZoomReranker] --> AN[analysis.py<br/>grid · report]
    end
    subgraph ev[vdrloc.eval]
        RM[retrieval_metrics.py<br/>nDCG · recall · MRR] --> SI[significance.py<br/>randomization test]
        SI --> TA[tables.py<br/>Holm · main table]
        BR[breakdown.py<br/>by content / query type]
    end
    VIZ[vdrloc.viz<br/>overlays · RQ1 report · zoom figure]
    CLI[cli.py · vdrloc] --> PIPE[pipeline.py]
    PIPE --> data & retrieval & loc & rr & ev & VIZ
```

| Module | Responsibility |
|---|---|
| `retrieval/base.py` | the `Retriever` interface (`index(corpus)`, `search(queries, k)`) and TREC run-file I/O |
| `retrieval/bm25.py`, `dense_text.py` | text retrievers over the page Markdown |
| `retrieval/late_interaction.py` | `PageEmbedding` (token vectors + the patch grid), MaxSim scoring, `LateInteractionRetriever`, `CacheOnlyEncoder` |
| `retrieval/colpali.py` | real encoders from `colpali-engine`; maps image tokens to a `(rows, cols)` grid |
| `retrieval/cache.py` | sharded on-disk cache of page and query embeddings, with a model fingerprint check |
| `retrieval/fusion.py` | reciprocal rank fusion of saved runs |
| `localization/attribution.py` | heatmaps from MaxSim: `argmax` (credit each token's best patch), `max`, `mean`, `argmax_smooth`, and `argmax_words` / `argmax_pads` (split by query token) |
| `localization/geometry.py` | grid cells to pixels, zone masks, smoothing, peak windows |
| `localization/metrics.py` | pointing and zone Dice / IoU against the best-matching annotator |
| `localization/baselines.py` | page-centre prior, random map, OCR word match |
| `rerank/zoom.py` | crop selection, re-encoding and score combination for the top-k pages |
| `rerank/analysis.py` | re-scoring saved crops for a grid of settings, picking the setting on `dev`, reports |
| `eval/*` | graded nDCG@k, recall, MRR; paired randomization tests; Holm correction; tables; per-group breakdowns |
| `viz/*` | heatmap overlays, the RQ1 report and review queue, the RQ3 example figure |

## One experiment, end to end

Taking RQ1 for ColQwen2.5 on one corpus as the example:

1. **Retrieve** (`vdrloc retrieve`, GPU). `build_retriever` reads `configs/retrievers/colqwen2_5.yaml`.
   `LateInteractionRetriever.index` encodes every page that is not yet cached; each page becomes a
   `PageEmbedding`: 755 token vectors of 128 numbers, plus `grid_index`, which says which tokens are
   image patches and where they sit (31 × 24 cells on a 1700 × 2200 page). Queries are encoded and
   cached the same way. MaxSim ranks the pages and the run is written as `run.trec`, with
   `metrics.json` and `per_query.json`.
2. **Localize** (`vdrloc localize`, CPU with `cache_only`). For every relevant (query, page) pair,
   `patch_attribution` turns the query and page vectors into a heatmap on the patch grid;
   `localize_pair` scores it against the evidence boxes (pointing, Dice at 5/10/20% of cells and at
   the oracle area). Baselines are scored on the same grid. Output: `localization_summary.json` and
   per-pair rows.
3. **Summarize** (`vdrloc summarize`, `vdrloc table`, `vdrloc rq1-report`). Workspace results are
   merged into the CSV and Markdown tables under `results/summary/`, with significance tests where
   systems are compared.

RQ2 uses steps 1 and 3 plus `vdrloc fuse`. RQ3 adds `vdrloc zoom`, which crops each top-k page around
its heatmap peak, encodes the crop with the same model and re-ranks, then `vdrloc zoom-grid` and
`vdrloc zoom-report` for tuning on `dev` and the held-out comparison.

## Workspace layout

```
$VDRLOC_HOME/
  embeddings/<retriever>/<corpus>/   manifest.json, meta.json, queries.pt, shard_*.pt
  results/<corpus>/<system>/         config.yaml, run.trec, metrics.json, per_query.json,
                                     localization_summary.json, zoom details, ...
  figures/                           overlays and other per-run figures
```

`VDRLOC_EMBEDDINGS` can point the cache somewhere else, for example a shared read-only folder,
while results are written to your own `VDRLOC_HOME`.

## Extending

- **A new retriever.** Implement `Retriever` (text) or a `MultiVectorEncoder` with
  `encode_images` / `encode_queries` (late interaction), register its `type` or `family` in
  `retrieval/factory.py`, and add a YAML in `configs/retrievers/`. The cache, MaxSim, heatmaps and
  every downstream step then work unchanged.
- **A new heatmap.** Add a method to `localization/attribution.py` and list it in `METHODS`; it
  becomes available to `vdrloc localize --methods`.
- **A new localization baseline.** Add a function in `localization/baselines.py` that returns a
  `(rows, cols)` map and wire its name into `run_localization` in `pipeline.py`.
- **Tests.** Each of these has an offline test pattern in `tests/` using the synthetic corpus and
  `FakeEncoder`; see [TESTING.md](TESTING.md).
