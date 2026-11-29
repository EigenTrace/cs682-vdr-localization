# Decision log

Newest first. When you change the plan, a default, or how a number is computed, add an entry:
date, decision, why, who. This becomes the "Experimental setup" and "Limitations" material for the
report.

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

- [ ] (C) Measured ColQwen2.5 throughput on an L4: pages/second, MB/page.
- [ ] (A) Licences of the seven corpora other than computer_science.
- [ ] (A) Which "Fin." column in V3 Table 1 is finance_en.
