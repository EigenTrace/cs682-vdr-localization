# Decision log

Newest first. When you change the plan, a default, or how a number is computed, add an entry:
date, decision, why, who. This becomes the "Experimental setup" and "Limitations" material for the
report.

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
