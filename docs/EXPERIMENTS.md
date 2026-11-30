# Experiments

How to run each part of the study, where outputs go, and the rules that keep the numbers honest.

## Protocol (non-negotiable)

1. **Tune only on `dev`** (computer_science). Any setting chosen by looking at results (zoom-in
   weight, crop size, heatmap threshold, RRF k) is chosen there and then frozen. Report tuned methods
   on `core_test` (hr, pharmaceuticals, finance_en).
2. **English queries, per-corpus retrieval**, as loaded by `vdrloc.data.load_corpus`.
3. **Primary metric** nDCG@10 (graded). Also Recall@1/5/10 and MRR@10.
4. **Significance:** paired randomization test over queries (`vdrloc compare`), p < 0.05, plus a
   95% bootstrap CI of the difference. Report the number of queries.
5. **Every number in the report** comes from a file in `results/summary/` produced by `vdrloc
   summarize`, and every run folder has its `config.yaml`.

## Outputs

Everything goes to `$VDRLOC_HOME/results/<corpus>/<system>/`:

| File | Written by | Contents |
|---|---|---|
| `run.trec` | retrieve, fuse, zoom | top-k pages per query (TREC format) |
| `metrics.json` | retrieve, fuse, zoom | mean metrics, per-content-type and per-query-type nDCG@10, timings, cache size |
| `per_query.json` | retrieve, fuse, zoom | metrics per query (input to `compare`) |
| `config.yaml` | retrieve, fuse, zoom | exact settings |
| `localization_<heatmap>.jsonl` | localize | one row per (query, relevant page): pointing, Dice/IoU at each fraction, spatial share |
| `localization_summary.json` | localize | means overall and by content type |
| `zoom_details.jsonl` | zoom | base score, crop score, crop box for each reranked page |

Page embeddings: `$VDRLOC_HOME/embeddings/<retriever>/<corpus>/`. Overlays:
`$VDRLOC_HOME/figures/<corpus>/<retriever>/`.

## Cost numbers (Member C)

```bash
# time page encoding on 100 pages spread over the corpus; touches no cache, run or metrics.json
vdrloc bench --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --pages 100
```

`bench` writes `bench_<device>.json` next to the run (pages/second, MB/page, peak GPU memory and
the projected size and encoding time of `core`).

Every late-interaction `vdrloc retrieve` also records these in `metrics.json`:

| Field | Meaning |
|---|---|
| `encode_seconds`, `pages_timed`, `pages_per_second` | page encoding, summed over every run that filled the cache (survives disconnects) |
| `index_seconds` | wall time of this call only: near zero when the pages were already cached |
| `encode_device`, `encode_dtype` | hardware and precision that produced the embeddings |
| `embedding_mb_per_page` | page shards on disk / cached pages |
| `query_latency_ms` | median over 20 single queries: encode (`query_encode_ms`) + score all pages (`query_score_ms`) |

Compare timings only between rows with the same `encode_device`.

**ColQwen2.5 on an 8 GB GPU:** add `--set low_vram=true encode_batch=32 page_batch=64`. The vision
tower and language model then take turns on the GPU (see [DECISIONS.md](DECISIONS.md)). The CPU copy
of the weights needs free system RAM: close browsers and other large programs, or swapping the two
parts becomes much slower.

## RQ2: retrieval baselines and fusion (Members B, C)

```bash
# text baselines
vdrloc retrieve --corpora core --retriever configs/retrievers/bm25.yaml
vdrloc retrieve --corpora core --retriever configs/retrievers/bge_m3.yaml
# visual retrievers (GPU)
vdrloc retrieve --corpora core --retriever configs/retrievers/colqwen2_5.yaml
vdrloc retrieve --corpora core --retriever configs/retrievers/colpali.yaml
vdrloc retrieve --corpora core --retriever configs/retrievers/colsmol.yaml
# fusion (needs the runs above)
vdrloc fuse --corpora core --systems bge_m3 colqwen2_5
vdrloc fuse --corpora core --systems bm25 colqwen2_5
# significance vs. the simple baseline
vdrloc compare --corpora core --baseline bm25 --systems bge_m3 colsmol colpali colqwen2_5 rrf_bge_m3+colqwen2_5
```

Per-type results for the failure analysis are in each `metrics.json`
(`ndcg@10_by_content_type`, `ndcg@10_by_query_type`).

**Sanity check:** ColQwen2.5 on computer_science should land near the 72.3 nDCG@10 in V3 Table 1
(that table may average languages; a few points of difference is fine, 20 is a bug).

## RQ1: localization (Member D)

```bash
vdrloc localize --corpora dev --retriever configs/retrievers/colsmol.yaml --max-pairs 20 --overlays 20   # alignment check
vdrloc localize --corpora core --retriever configs/retrievers/colqwen2_5.yaml \
    --methods argmax argmax_smooth max --baselines center random
vdrloc overlay --corpus computer_science --retriever configs/retrievers/colqwen2_5.yaml --query-id 0 --corpus-id 157
```

Metrics per (query, relevant page) pair:

- **pointing**: the centre of the hottest grid cell lies inside some evidence box.
- **dice@f / iou@f**: predicted zone = top fraction f of grid cells; compared with each annotator's
  zone (union of their boxes) at 1/4 page resolution; best annotator counts (as in V3).
- **dice@oracle**: f = that annotator's true zone area, i.e. how well the heatmap ranks cells,
  independent of a threshold.
- **spatial_share**: share of the MaxSim score that came from image-patch tokens (the rest went to
  prompt or global-view tokens, which have no location).

Reference points from V3: Dice 0.089 (Qwen3-VL-30B boxes), 0.065 (Gemini 3 Pro boxes), 0.602
(two humans). Only pairs with boxes are scored; only relevant pages need embeddings, so RQ1 can
start before the whole corpus is encoded.

## RQ3: zoom-in reranking (Member E)

```bash
# tune on dev only
vdrloc zoom --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --k 10 --fraction 0.1 --weight 0.5
# controls at the chosen setting
vdrloc zoom --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --mode random  --k 10 --fraction 0.1 --weight 0.5
vdrloc zoom --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --mode full \
    --crop-retriever configs/retrievers/colqwen2_5_hires.yaml --k 10 --weight 0.5
# frozen setting on held-out corpora, then test against the base run
vdrloc zoom --corpora core_test --retriever configs/retrievers/colqwen2_5.yaml --k 10 --fraction 0.1 --weight 0.5
vdrloc compare --corpora core_test --baseline colqwen2_5 --systems colqwen2_5__zoom_attribution_k10_f0.1_w0.5
```

`new_score = base_score + weight × MaxSim(query, crop)` for the top k pages; the crop is a window
covering `fraction` of the page around the peak of the smoothed heatmap (padded, at least
`min_side` of each page side). Cost: k extra page encodings per query; report it.

## Stretch: LoRA fine-tune (Member C)

```bash
vdrloc train-lora --config configs/train/colsmol_lora.yaml --set dry_run=true     # wiring check, no training
vdrloc train-lora --config configs/train/colsmol_lora.yaml                       # max_steps: 5 first
vdrloc train-lora --config configs/train/colsmol_lora.yaml --set training.max_steps=-1
```

Then copy `configs/retrievers/colsmol.yaml` to `colsmol_lora.yaml`, set `name: colsmol_lora` and
`checkpoint:` to the output folder, and rerun retrieval and localization.

## Collecting results for the report

```bash
vdrloc summarize --corpora core          # writes results/summary/retrieval.csv and localization.csv
git add results/summary/ && git commit -m "exp: update summary tables"
```

`summarize` merges into the committed CSVs: rows for (corpus, system) pairs it did not recompute are
kept, so members can summarize from their own workspaces one after another (`--replace` rewrites
the files from scratch).

The main results table (Member A) tests every row against a baseline on each corpus and writes
`results/summary/main_table.{md,tex,csv}`:

```bash
vdrloc table --corpora core --baseline bm25 \
  --systems bm25 bge_m3 colsmol colpali colqwen2_5 rrf_bge_m3+colqwen2_5
```

↑ / ↓ mark a significant gain / loss against the baseline (paired randomization test,
Holm-corrected across the systems of each corpus, p < 0.05); bold is the best value in a column;
"–" means that run is not in the workspace. `notebooks/a-integration.ipynb` first collects everyone's
`results/` into one workspace, then runs this.

## Adding a new retriever or heatmap method

- Retriever: implement `index(corpus)` and `search(queries, k) -> Run` (see
  `vdrloc/retrieval/base.py`), add a `type` branch in `retrieval/factory.py`, a YAML in
  `configs/retrievers/`, and a test with the synthetic corpus.
- Late-interaction model: implement `encode_images` / `encode_queries` returning `PageEmbedding`s
  with a correct `grid_index` (see `retrieval/colpali.py`), then verify alignment with overlays.
- Heatmap method: add it to `METHODS` in `localization/attribution.py` with a test in
  `tests/test_localization.py`.
