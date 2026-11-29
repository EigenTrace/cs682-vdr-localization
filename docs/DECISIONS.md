# Decision log

Newest first. When you change the plan, a default, or how a number is computed, add an entry:
date, decision, why, who. This becomes the "Experimental setup" and "Limitations" material for the
report.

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
