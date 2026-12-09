# Decision log

Newest first. When you change the plan, a default, or how a number is computed, add an entry:
date, decision, why, who. This becomes the "Experimental setup" and "Limitations" material for the
report.

### 2026-12-09 · ColQwen2.5 localization on core: the hottest cell is usually blank background · A (Linfeng)

**Run.** D's ColQwen2.5 run did not arrive, so A ran it on all four core corpora from C's shared
caches without a GPU (new `--set cache_only=true`: pages and queries come from the cache and no
model is loaded). Same pairs, metrics and centre/random baselines as the ColSmol run; heatmaps
`argmax`, `argmax_smooth`, `max`, plus `argmax_words` / `argmax_pads` (below). D's `rq1-report`
(cherry-picked from `d/rq1-localization-report`, authorship kept) wrote `rq1_by_content_type.csv`
and the review queue `rq1_failure_review.csv` (not yet annotated). OCR word match exists for
computer science only (B's run, ColSmol grid: 0.59 pointing).

**Result.** Taken at face value, the ColQwen2.5 heatmap localizes worse than ColSmol's and worse
than the page centre on every corpus:

| Pointing | C.S. | HR | Pharma. | Fin. (EN) |
|---|---:|---:|---:|---:|
| ColQwen2.5 `argmax` | 0.24 | 0.27 | 0.54 | 0.18 |
| ColQwen2.5 `argmax`, blank cells ignored | 0.52 | 0.61 | 0.75 | 0.52 |
| Page centre | 0.35 | 0.44 | 0.79 | 0.26 |
| Page centre, blank cells ignored | 0.35 | 0.47 | 0.80 | 0.34 |
| Random | 0.19 | 0.28 | 0.57 | 0.17 |
| Hottest cell is blank (`argmax`) | 76% | 68% | 67% | 80% |

Dice@oracle: `argmax` 0.28 / 0.29 / 0.59 / 0.20, `argmax_smooth` 0.31 / 0.33 / 0.61 / 0.21, centre
0.31 / 0.40 / 0.70 / 0.24. `spatial_share` is 0.87–0.89 (ColSmol 0.63: its 64 global-view tokens
take the rest). ColSmol on C.S. for comparison: pointing 0.46, hottest cell blank 42%, 0.52 with
blank cells ignored.

**All three retrievers.** ColPali and ColSmol were run the same way from C's caches (ColSmol on C.S.
is B's earlier run). The order of raw pointing is the reverse of retrieval quality (mean nDCG@10
54.9 / 57.6 / 65.5), and it follows how often the hottest cell is blank:

| `argmax` pointing: as is / blank cells ignored (hottest cell blank) | C.S. | HR | Pharma. | Fin. (EN) |
|---|---|---|---|---|
| ColSmol | 0.46 / 0.52 (42%) | 0.43 / 0.58 (46%) | 0.71 / 0.76 (28%) | 0.37 / 0.53 (51%) |
| ColPali | 0.34 / 0.46 (57%) | 0.36 / 0.55 (52%) | 0.55 / 0.73 (62%) | 0.22 / 0.52 (70%) |
| ColQwen2.5 | 0.24 / 0.52 (76%) | 0.27 / 0.61 (68%) | 0.54 / 0.75 (67%) | 0.18 / 0.52 (80%) |

With blank cells ignored the three are within 0.06 of each other on every corpus. The `max` map
(ColPali's usual "similarity map") is worst for ColPali: pointing 0.03–0.20, hottest cell blank
83–94%. Three models are too few to call this a trend; it is an observation worth one sentence in
the report. Figure: `figures/rq1_models_pointing.png`.

**Why: blank "catch-all" cells.** In 67–80% of pairs the hottest cell is blank background (more
than 90% of its pixels brighter than grey level 245; `scripts/rq1_blank_cells.py`), and a median
of 6–7 query tokens take their best match on that one cell. When the hottest cell has content,
pointing is 0.53 on C.S. With blank cells masked (decided from the page image alone, no labels),
ColQwen2.5 beats the masked centre on C.S., HR and finance but not on pharmaceuticals, whose
evidence covers most of each slide. The cells' text still carries the signal; the raw peak does not.
This resembles the background "register" tokens reported for vision transformers (Darcet et al.,
ICLR 2024); we did not test that link. Example: `figures/rq1_blank_peak_example.png` (q0, page 157).

**Caveat.** The blank-cell analysis was designed after seeing the C.S. numbers and then applied
unchanged to all corpora; the threshold (245 / 90%) was not tuned. It is an explanation, not a
tuned method.

**Whole-question tokens do not localize better.** colpali-engine appends 10 augmentation tokens to
every query; with left-to-right attention only they have seen the whole question (checked: for all
1,206 core questions the last 10 cached vectors are these tokens). Raw pointing with only them:
0.22 / 0.25 / 0.52 / 0.16, below the question's own tokens (0.31 / 0.35 / 0.57 / 0.22), because
they land on blank cells even more often. With blank cells masked the two are within 0.03.

**Link to RQ3.** The zoom-in crop is centred on the peak of `argmax_smooth`, which is blank in
76 / 68 / 67 / 79% of relevant pairs. That is consistent with heatmap crops doing no better than
random crops. Measured on relevant pages, not on the top-5 pages the reranker actually cropped.

### 2026-12-01 · Core retrieval results integrated (RQ2) · A (Linfeng)

**Sources.** C's per-query results come from `cs682-vdr/workspace/member_c_core_results_rtx5070_bf16.zip`;
their means match the committed `retrieval.csv` for all 12 runs. B's BM25 and BGE-M3 runs come from
the `cs682-vdr-member-b` Drive folder; B's BM25 equals A's independent run to four decimals. A
computed the fusion runs with `vdrloc fuse` from those run files. Tables:
[`main_table.md`](../results/summary/main_table.md) (against BM25),
[`vs_colqwen2_5.md`](../results/summary/vs_colqwen2_5.md) and
[`vs_colsmol.md`](../results/summary/vs_colsmol.md) (does fusion beat the visual run alone?), and
[`rq2_by_content_type.csv`](../results/summary/rq2_by_content_type.csv) with
`results/summary/figures/rq2_by_content_type.png` (`scripts/rq2_content_types.py`).

**Findings** (nDCG@10 × 100, mean of C.S., HR, Pharma., Fin. (EN); significance from a paired
randomization test, Holm-corrected per corpus):

1. ColQwen2.5 beats BM25 significantly on all four corpora (65.5 vs 54.9). ColPali beats it on C.S.
   and Pharma. but loses on Fin. (45.6 vs 50.7). ColSmol ties it (54.9).
2. BGE-M3 is below BM25 (51.2), significantly on Fin. (41.4). B's truncation count explains part
   of this: 44% of Fin. pages and 23% of HR pages exceed BGE-M3's 1,024 tokens. B's 2,048-token run
   exists only for C.S., where 1.8% of pages exceed it and the score barely moves (63.4 → 63.7).
   **Open:** run `bge_m3_2048` on `finance_en` and `hr`.
3. Equal-weight RRF *hurts* the strong visual retriever. RRF(BM25, ColQwen2.5) scores 63.7 vs 65.5,
   significantly worse on C.S.; RRF(BGE-M3, ColQwen2.5) is significantly worse on C.S., HR and Fin.
   It *helps* the weak one: RRF(BGE-M3, ColSmol) +1.9, significant on C.S. and Pharma.
4. By content type (pooled over core; a query counts for every type among its relevant pages),
   ColQwen2.5's gain over BM25 is largest on tables (+13.4) and about +10 on text, charts,
   infographics and images. Text retrieval wins on no content type.
5. Pages with empty extracted text are 0–1.1% of each corpus and none is relevant to any query, so
   "invisible to text retrievers" does not drive the gap in V3.

**RQ1 preview** (B's dev run for the OCR baseline: ColSmol on C.S., all 1,049 pairs, now in
`localization.csv`). Pointing: argmax 0.459, max 0.470, centre 0.339, random 0.213, OCR word match
**0.588**. Dice@oracle: argmax 0.281, centre **0.314**, random 0.202, OCR 0.271. ColSmol's heatmap
finds the evidence more often than chance or the page centre, but less often than plain word
matching, and its zone overlaps the evidence no better than a centred box. For scale, V3 reports
zone F1 of 0.065–0.089 for VLM-drawn boxes and 0.602 between humans.

### 2026-11-30 · Data statistics and evidence-box audit · A (Linfeng)

**Statistics** for all eight corpora are in `results/summary/data_stats.md`
(`vdrloc stats --corpora all --markdown ...`). Pages and English queries match the registry for all
eight; core = 7,725 pages, 1,206 English queries, 5,973 relevant (query, page) pairs, 9,953 boxes.
Four pairs have no boxes (HR 3, Pharma 1) and are skipped by RQ1. Physics and Energy use one content
type, `Mixed`, that the other corpora do not.

**Box audit** on `core` (`vdrloc audit-boxes --corpora core --figures 20`, numbers in
`results/summary/box_audit.csv`):

| | C.S. | HR | Pharma. | Fin. (EN) |
|---|---:|---:|---:|---:|
| pairs with two annotators | 15% | 16% | 19% | 21% |
| boxes outside the page | 0 | 0 | 0 | 0 |
| zero-area boxes (stray clicks) | 0 | 2 | 3 | 1 |
| relevant pages in landscape | 0 | 32 | 759 | 0 |
| page share inside the evidence, median (p10–p90) | 13.8% (3–46) | 17.9% (5–50) | **58.9%** (14–89) | 11.0% (2–35) |

By eye, 20 random pairs (5 per corpus, seed 0): every box sits on content that bears on the query,
and the coordinates line up with the page image, so there is no scaling problem. What varies is
granularity:

- from one sentence (C.S. q174, Pharma. q2073) to a whole slide (Pharma. p885, p1148), half a page
  (HR q127) or one page of a two-page spread (Pharma. q21);
- boxes are hand-drawn and often loose by about one text line, and some include a nearby heading
  or a paragraph that does not answer the question (C.S. q1199, HR q14, Fin. q160);
- where two annotators boxed the same page they chose the same region with different extents
  (HR q85), which supports scoring the best-matching annotator.

**Consequences for RQ1:**

1. Pharmaceuticals is mostly landscape slides whose box covers most of the slide. A predicted zone
   of 20% of the page can reach at most Dice = 2·0.2 / (0.2 + 0.589) ≈ 0.51 against the median box
   there, and the centre prior is strong. Report Dice per corpus, lead with `dice@oracle` (zone size
   = the true evidence share), and do not average Dice over corpora without saying so.
2. On C.S., HR and finance the median evidence covers 11–18% of the page, so the 10% zone is the
   closest fixed setting.
3. Zero-area boxes add nothing to the evidence masks and are left as they are.

### 2026-11-29 · Embeddings on Drive for D and E · C (Parthav)

`cs682-vdr/workspace/embeddings/{colqwen2_5,colpali,colsmol}/` (link in [COLAB.md](COLAB.md)) now
holds the bf16 caches behind the `core` results below: 135 files, 5,677,996,834 bytes. They were
uploaded with rclone. `rclone check` (MD5, local against Drive) reports 135 matching files and 0
differences, and there are no duplicate paths. `vdrloc check-cache` was run on the local copies.

- Read them only; do not delete or re-encode into the shared cache. On CPU or Mac, add
  `--set dtype=bfloat16`. The link is view only, so write your outputs somewhere else.
- Use code from `c/visual-retrieval-cost` until it is merged (loading ColPali needs its fix).
- Do **not** use `embeddings/_old_t4_colqwen2_5/` (partial T4 cache) or `workspace/_invalid_fp16/`.

### 2026-11-29 · All three visual retrievers on `core` (RTX 5070 Laptop, bf16) · C (Parthav)

12 runs, English queries (215 / 318 / 364 / 309). `vdrloc check-cache` passes for all 12 caches:
every page present, no NaN / inf in pages or queries, one dtype (bfloat16). nDCG@10, with ViDoRe V3
**Table 9** (English queries, English datasets) in brackets, in points:

| System | computer_science | hr | pharmaceuticals | finance_en | mean |
|---|---|---|---|---|---|
| ColQwen2.5 | 0.7706 (75.2) | 0.6022 (59.2) | 0.6319 (60.9) | 0.6173 (61.2) | 0.6555 |
| ColPali | 0.7223 (72.5) | 0.5336 (53.3) | 0.5907 (57.7) | 0.4563 (43.3) | 0.5757 |
| ColSmol-256M | 0.6104 (57.4) | 0.4959 (46.0) | 0.5443 (51.4) | 0.5447 (47.7) | 0.5488 |

- **Use Table 9, not Table 1, for comparisons.** Table 1 (ColQwen2.5: 72.3 on C.S.) is the one the
  paper contrasts with its mono-lingual tables as cross-lingual, and it runs lower. Against Table 9,
  ColQwen2.5 differs by +0.5 to +2.3 points, ColPali by -0.3 to +2.3, ColSmol by
  +3.0 to +6.8. We do not know why ColSmol is consistently higher than reported. The `dev` gate
  stayed the one agreed beforehand (67.3–77.3, from Table 1).
- In Table 9, "Fin." is the only finance column among the English datasets, so we read it as
  finance_en. Values were taken from the arXiv HTML of 2601.08620 on 2026-11-29 by an AI web reader
  that quoted the rows; check them against the PDF before using them in the report.
- **ColPali is below ColSmol on finance_en** (0.4563 vs. 0.5447). Table 9 shows the same order (43.3
  vs. 47.7). Before finding it we checked: no hub pages in the top 10, saved scores reproduce from
  `run.trec`, 1,031 tokens per page with unit norm, 12 re-encoded pages identical to the cache, and
  the only duplicate embeddings are 4 groups of pixel-identical pages (none labelled relevant). Its
  gap to ColSmol is large on numerical queries and chart pages. A likely reason is ColPali's
  448×448 input on dense pages, which we did not test.

Cost on this GPU (**not an L4**), encoding summed over the four corpora (7,725 pages):

| System | encode time | pages/s (per-corpus range) | MB/page | embeddings | median query latency |
|---|---|---|---|---|---|
| ColQwen2.5 | 1.64 h | 1.31 (0.93–1.61) | 0.188 | 1.42 GiB | 201–321 ms |
| ColPali | 0.64 h | 3.35 (3.31–3.42) | 0.256 | 1.93 GiB | 146–331 ms |
| ColSmol-256M | 0.90 h | 2.38 (2.14–2.84) | 0.253 | 1.91 GiB | 186–381 ms |

Setup: ColQwen2.5 `low_vram=true encode_batch=32 page_batch=64`; ColSmol and ColPali
`encode_batch=1 page_batch=64`. **Timings are noisy:** other programs ran on the laptop, and
ColQwen2.5 slowed sharply when free system RAM fell to about 1 GB (one 256-page shard took 448 s,
others about 160 s); we infer that `low_vram` was re-reading the CPU copy of the weights from disk.
Latency grows with corpus size and was also measured under varying load, so do not read small
differences between systems as real. ColQwen2.5 computer_science was searched
again from its cache during the `core` run: same nDCG@10, `index_seconds` now 0.59 (use
`encode_seconds`), latency 261 ms (254 ms in the first run).

Problems found and fixed on the way:

- **ColPali did not load** with transformers 5.24.1: the unused text-generation head stayed on the
  `meta` device. It is now replaced by a pass-through, and the processor's all-ignored `labels` are
  dropped (they made the model compute a loss from that head). Checked: all 605 base and 254 adapter
  tensors equal the checkpoint files, and there is a GPU test (`tests/test_colpali_head.py`).
- `vdrloc retrieve` with several corpora kept the previous model loaded while loading the next
  (fixed, with a test). The long runs used one corpus per command.
- One ColQwen2.5 run was stopped by Claude Code's low-memory safeguard and resumed from the saved
  shards.

### 2026-11-28 · ColSmol on `dev` rerun (RTX 5070, bf16) · C (Parthav)

Full computer_science run (1,360 pages, 215 English queries): nDCG@10 0.6104, nDCG@5 0.5802,
Recall@1/5/10 0.2519 / 0.5254 / 0.6490, MRR@10 0.7535. `check-cache`: 1,360 / 1,360 pages, no NaN /
inf, one dtype (bfloat16). `encode_batch=1 page_batch=64`. Cost: 2.17 pages/s (627 s), 0.2825
MB/page, median query latency 247 ms (103 ms encode + 143 ms scoring, 20 queries). The Intel fp16
run below scored 0.6123, 0.002 higher: two GPUs and two precisions agree closely. This is a
consistency check, not a comparison with a published number (we have none for ColSmol).
`results/summary/retrieval.csv` now holds this RTX 5070 row in place of the Intel one.

### 2026-11-28 · ColQwen2.5 `dev` sanity check passes (RTX 5070, bf16) · C (Parthav)

Full computer_science run (1,360 pages, 215 English queries): nDCG@10 0.7706, nDCG@5 0.7346,
Recall@1/5/10 0.3068 / 0.6539 / 0.8117, MRR@10 0.8785. V3 Table 1 reports 72.3; the agreed band is
67.3–77.3, so the run passes, near the upper edge (+4.8 points). V3's table may average query
languages (not verified), so we do not read the gap as meaningful. `check-cache`: 1,360 / 1,360
pages, no NaN / inf in pages or queries, one dtype (bfloat16). Setup: `low_vram=true
encode_batch=32 page_batch=64`, transformers 5.24.1, peft 0.20.0, colpali-engine 0.3.18, PyTorch
2.13.0+cu130. Cost: 0.99 pages/s (1,376 s), 0.1877 MB/page on disk, median query latency 254 ms
(137 ms encode + 116 ms scoring 1,360 pages, 20 queries).

### 2026-11-28 · ColQwen2.5 throughput, and `low_vram` for 8 GB GPUs · C (Parthav)

**Hardware: GeForce RTX 5070 Laptop GPU (8 GB), Windows 11, driver 591.97. It is not the L4 that
TASKS.md names** (none was available), so these timings do not describe an L4.

100 pages of computer_science, bf16, `low_vram=true encode_batch=32`: **0.91 pages/s** (1.09
s/page), **0.1872 MB/page** (755 tokens/page), 5.86 GB peak allocated; projected for `core`: 1.41
GB of embeddings, 2.35 h of encoding. The full `dev` run above measured 0.99 pages/s.

Why `low_vram` exists: the stock path ran at 0.0485 pages/s (20 pages, `encode_batch=1`, 7.73 GB
peak, 44 h projected for `core`). The bf16 weights alone are 7.11 GiB (vision tower 1.24, language
layers 5.28, token embeddings 0.58), but the driver reported only 6.83 GiB of 7.96 free before
loading, and 0 free after. We infer that Windows moved the overflow to system RAM. `low_vram` runs
the vision tower over a group of pages, then the language model, with only one on the GPU, and
looks tokens up in a CPU copy of the embedding table. Weights, precision and model code are
unchanged. On 8 computer_science pages and 3 queries a prototype of the two stages gave outputs
identical to the stock path (max absolute difference 0.0, bf16). The repository version, which
also keeps the embedding table on the CPU, passes a GPU test against the stock path on a synthetic
page and query (`pytest -m gpu tests/test_offload.py`, tolerance 1e-3). With the same 20 pages it
ran at 1.24 pages/s. The option is off by default.

### 2026-11-28 · ColSmol on `dev` (Intel Arc A370M, fp16) · C (Parthav)

Full computer_science run (1,360 pages, 215 English queries): nDCG@10 0.6123, nDCG@5 0.5846,
Recall@1/5/10 0.2583 / 0.5278 / 0.6471, MRR@10 0.7565. `vdrloc check-cache`: 1,360 pages, no NaN /
inf in pages or queries, one dtype. Cost on this laptop GPU (4 GB), `encode_batch=1`: 0.10 pages/s
(13,141 s), 0.28 MB/page, median query latency 4.2 s (2.1 s encode + 1.8 s scoring, 20 queries).
These timings describe this GPU only, not an L4. fp16 was chosen after a 4-page check against fp32
on CPU (min token cosine 0.9999; bf16 gave 0.980); on this card fp32 does not fit and batches over 1
were slower per page. The full run was not repeated in another precision. V3 gives no ColSmol
number to compare with.

### 2026-11-28 · ColQwen2.5 must not run in fp16 on a T4 · C (Parthav)

On a free Colab T4 (transformers 5.22.1, peft 0.20.0, colpali-engine 0.3.18), a ColQwen2.5 `dev`
run in fp16 scored 10.69 nDCG@10 (V3 Table 1: 72.3). All 253 adapter modules had loaded. 9 of the
1,360 cached page embeddings contained NaN / inf, and `torch.topk` ranks NaN above every real
score, so broken pages take the top ranks of the affected queries without any error. Same 20
queries over the same 164 pages: fp16 nDCG@10 0.571 with 2 broken pages, bf16 (emulated) 0.927
with none (subset scores, not comparable with full-corpus numbers). Decisions: `dtype: auto` keeps
bf16 on a T4; encoding, the embedding cache and ranking now raise on non-finite values; the cache
records the model dtype and refuses to mix precisions. Do not use embeddings or runs made with
ColQwen2.5 in fp16.

### 2026-11-19 · LoRA starter continues the released adapter · repo setup

`vidore/colSmol-256M` (and `colqwen2.5-v0.2`) are LoRA adapters on `-base` models. The starter
loads the base model and continues training the released adapter (`init_from: released_adapter`,
9.8M trainable parameters for ColSmol); `new_adapter` trains a fresh one as an ablation. Verified on
CPU up to the trainer (`dry_run: true`); a real step needs a GPU (a 7 GB CPU machine ran out of
memory on the first step).

### 2026-11-19 · Fine-tune is a stretch goal · team

The project starts on Nov 19 with the final report due Dec 15. RQ1–RQ3 use released checkpoints
and fit the schedule; the ColSmol LoRA fine-tune starts only if the Week 2 checkpoint (Dec 2) is
met.

### 2026-11-19 · Core subset = English-document corpora · repo setup

The proposal listed Physics in the core subset, but Physics and Energy are French-language
documents (checked on the Hub; V3 Table 6). Core is now computer_science, hr, pharmaceuticals,
finance_en (~7.7K pages, ~1.2K English queries). French-document corpora move to `extension`.

### 2026-11-19 · Zone metric follows ViDoRe V3 · repo setup

Each annotator's boxes are merged into one zone; prediction vs. zone by pixel overlap (Dice = F1,
IoU); best annotator counts (V3 Sec. 3.3, 4.3). Rasterized at 1/4 page resolution. Predicted zone
= top-f grid cells, with f in {0.05, 0.1, 0.2, oracle}.

### 2026-11-19 · MaxSim keeps non-spatial tokens · repo setup

Retrieval scores use every token the model outputs (as the released models do). Heatmaps only
cover image-patch tokens, so we report `spatial_share`, the fraction of the score that patches
account for. ColSmol's 64 global-view tokens and all prompt tokens are non-spatial.

### 2026-11-19 · Zoom-in crops use a window around the smoothed peak · repo setup

On real ColSmol heatmaps (computer_science, 16 pairs) argmax hot cells are scattered, so the
bounding box of the top 10% of cells covered nearly the whole page. Default crop is now a window
covering `fraction` of the page around the peak of a 3×3 binomial-smoothed heatmap
(`crop_strategy: peak_window`); the old behaviour stays available as `top_cells`.

### 2026-11-19 · Patch-grid mapping verified on real pages · repo setup

With colpali-engine 0.3.18 on a 1700×2200 page: ColPali 32×32 (page squashed to 448×448),
ColQwen2.5 31 rows × 24 columns (744 tokens, from `image_grid_thw` / merge size 2), ColSmol 32×32
(4×4 tiles of 8×8 tokens + 64 global tokens). All resize the full page onto the grid, so cell (r,c)
covers an equal fraction of the page. Overlays on real queries put hot cells on query words.

### 2026-11-19 · First real localization numbers (sanity only) · repo setup

ColSmol on 16 computer_science pairs (CPU): pointing 0.50 (centre prior 0.38, random 0.25);
Dice@oracle 0.29 (centre prior 0.35). Too few pairs to conclude anything, but it shows the centre
prior is a strong baseline on text-heavy pages, so RQ1 must report it.

## Open items

- [x] (C) Measured ColQwen2.5 throughput: pages/second, MB/page. **Measured on an RTX 5070 Laptop
  GPU, not on the L4 the task names**; see the 2026-11-28 entry. L4 timings are still unmeasured.
- [ ] (A) Licences of the seven corpora other than computer_science.
- [ ] (A) Which "Fin." column in V3 Table 1 is finance_en.
