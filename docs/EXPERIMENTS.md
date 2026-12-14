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
vdrloc rq1-report --corpora dev --systems colsmol colqwen2_5 colpali
```

No GPU needed once the pages are encoded: `--set cache_only=true` reads pages and queries from the
embedding cache (e.g. C's shared caches via `VDRLOC_EMBEDDINGS`) and never loads the model. This is
how the ColQwen2.5 core run was made (A, Dec 9):

```bash
export VDRLOC_EMBEDDINGS=/path/to/shared/embeddings
vdrloc localize --corpora core --retriever configs/retrievers/colqwen2_5.yaml --set cache_only=true \
    --methods argmax argmax_smooth max argmax_words argmax_pads --baselines center random
for r in colpali colsmol; do
  vdrloc localize --corpora core --retriever configs/retrievers/$r.yaml --set cache_only=true \
      --methods argmax argmax_smooth max --baselines center random
done
vdrloc rq1-report --corpora core --systems colqwen2_5 colpali colsmol
python scripts/rq1_blank_cells.py --corpora core --system colqwen2_5     # peaks on blank background
python scripts/rq1_blank_cells.py --corpora core --system colsmol --methods argmax argmax_smooth max
python scripts/rq1_blank_cells.py --corpora core --system colpali --methods argmax argmax_smooth max
```

`argmax_words` / `argmax_pads` split the argmax map by query token: colpali-engine appends 10
augmentation tokens to every query, and with left-to-right attention only those have seen the whole
question (checked: for all 1,206 core questions the last 10 cached query vectors are these tokens).
The peak of the `max` map is the single strongest query-token/cell match.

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

Run `rq1-report` after the localization commands. It reads saved summaries and creates
`results/summary/rq1_by_content_type.csv`, a two-panel PNG, and
`rq1_failure_review.csv` (up to 100 lowest-Dice pairs where argmax misses the box).
The CSV has blank `failure_type` and `notes` columns for manual annotation. Inspect each pair
with `vdrloc overlay --corpus ... --retriever ... --query-id ... --corpus-id ...`;
use categories such as title instead of value, legend, repeated header, nearby evidence,
or grid alignment issue. Report counts only after reviewing the examples. The V3 reference
lines in the figure use predicted boxes, so they are context rather than directly comparable
to our oracle-threshold heatmap Dice.

## RQ3: zoom-in reranking (Member E)

```bash
R=configs/retrievers/colqwen2_5.yaml
# 1. tune on dev only: encode crops once per (crop strategy, fraction) at k=10 ...
for s in peak_window top_cells; do for f in 0.05 0.1 0.2; do
  vdrloc zoom --corpora dev --retriever $R --k 10 --weight 0.5 --fraction $f --crop-strategy $s
done; done
# ... then sweep k x weight offline (no GPU) and save the best attribution cell as its own run
# (best nDCG@10 among cells whose median crop covers <= 50% of the page: --max-crop-area)
vdrloc zoom-grid --corpora dev --systems <the six runs above> --save-best \
    --out results/summary/zoom_dev_grid_colqwen2_5.csv
# 2. controls at the chosen setting (ColQwen2.5: peak_window, f=0.1, k=5, w=0.25)
vdrloc zoom --corpora dev --retriever $R --mode random --crop-strategy peak_window --fraction 0.1 --k 5 --weight 0.25
vdrloc zoom --corpora dev --retriever $R --mode full --crop-retriever configs/retrievers/colqwen2_5_hires.yaml --k 5 --weight 0.25
# 3. significance overall and on Table / Chart queries; qualitative figure
vdrloc zoom-report --corpora dev --baseline colqwen2_5 --systems <zoom run> <controls>
vdrloc zoom-figure --corpus computer_science --retriever $R --system <zoom run> --n 3
# 4. frozen setting on held-out corpora, same report
vdrloc zoom --corpora core_test --retriever $R --crop-strategy peak_window --fraction 0.1 --k 5 --weight 0.25
```

On Unity the same steps are scripted in `scripts/unity/`: `zoom_grid_dev.sbatch` (step 1, array
job), `zoom_select_dev.sbatch` (steps 1b–3, picks the setting from the grid CSV),
`zoom_core_test.sbatch` (step 4 + report, re-picks the same setting from dev only). Choose the
retriever with `sbatch --export=ALL,R=<retriever yaml>`; ColSmol is the default.

`new_score = base_score + weight × MaxSim(query, crop)` for the top k pages; the crop is a window
covering `fraction` of the page around the peak of the smoothed heatmap (`peak_window`) or the
bounding box of the top `fraction` of cells (`top_cells`), padded and at least `min_side` of each
page side. Crop scores do not depend on `weight`, and the top-k crops of a smaller k are a prefix of
a larger k's, so `zoom-grid` derives every (k, weight) cell exactly from one k=10 run
(`zoom_details.jsonl`). Each run also records the crop's share of the page (`area` in
`zoom_details.jsonl`, `median_crop_area` in the grid). `top_cells` crops of ColQwen2.5 cover the
whole page (scattered heatmaps), so they are a same-resolution re-encode, not a zoom; the selection
rule skips cells with a median crop above 50% of the page. Cost: k extra page encodings per query; `metrics.json` records
`extra_encodings_per_query` and `seconds_per_query`.

Outputs: `results/summary/zoom_dev_grid[_<retriever>].csv` (grid with paired tests vs. the base
run), `zoom_dev_report[_<retriever>].csv`, `zoom_core_test_report_<retriever>_<corpus>.csv`, and
`$VDRLOC_HOME/figures/computer_science/<zoom run>/zoom_examples.png`. ColSmol files have no suffix.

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
