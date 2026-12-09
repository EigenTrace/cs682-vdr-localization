# Tasks by team member

Five owners, one area each. Every task names its deliverable (what goes in the report) and what it
depends on. Tick boxes in pull requests as you go. Dates are the checkpoints from the
[README timeline](../README.md#timeline-today-nov-19--final-report-due-dec-15).

Names are placeholders until each member fills in the README team table.

## Everyone, by Sun Nov 22

- [ ] Accept the GitHub invite; clone; `make install`; `vdrloc smoke` passes locally.
- [ ] Open the Colab quickstart notebook on an L4 runtime; smoke test passes there too.
- [ ] Add your name and GitHub handle to the README team table (your first PR; practice the workflow).
- [ ] Read the proposal and [docs/DATA.md](DATA.md).

---

## Member A: data, evaluation, integration (suggested: Linfeng Lyu)

Code: `src/vdrloc/data/`, `src/vdrloc/eval/`, `.github/workflows/ci.yml`, `results/summary/`

**Week 1 (by Nov 25)**
- [x] Run `vdrloc stats --corpora all`; put the table in `results/summary/data_stats.md` (feeds the report's Data section). *(Nov 30; `--markdown` writes it.)*
- [x] Spot-check 20 qrels by eye: do the boxes sit on the evidence? (`vdrloc overlay ... --method max` or plot boxes only.) Log anything odd in `docs/DECISIONS.md`. *(Nov 30, `vdrloc audit-boxes`; see DECISIONS.md.)*
- [x] Verify the corpora registry against the Hub for all 8 corpora (`pytest -m network`, plus loading each once). *(Nov 30: pages and English queries match for all 8.)*
- [ ] Set up branch protection for `main` (see CONTRIBUTING) and create GitHub issues from this file.

**Week 2 (by Dec 2)**
- [x] `vdrloc compare` tables for every system vs. BM25 on each core corpus (paired randomization test, 95% CI). *(Dec 1: in `vdrloc table`, `results/summary/main_table.csv` has every p-value and CI.)*
- [x] `vdrloc summarize --corpora core` → `results/summary/retrieval.csv`, `localization.csv`; keep them current. *(Dec 1: B + C + fusion; keep updating.)*
- [x] Main results table (systems × corpora, nDCG@10 with significance markers) for slides and report. *(Dec 1: `results/summary/main_table.{md,tex,csv}`.)*

**Through Dec 15**
- [ ] Integrate everyone's figures and tables; own the report skeleton (LaTeX template) and final edit.
- [ ] Review PRs that touch `data/` or `eval/`.

Depends on: nothing (start immediately). Others depend on A's loader and metrics, which already work.

---

## Member B: text baselines and fusion (RQ2)

Code: `retrieval/bm25.py`, `retrieval/dense_text.py`, `retrieval/fusion.py`, `localization/baselines.py` (OCR)

**Week 1**
- [x] BM25 on all core corpora (CPU): `vdrloc retrieve --corpora core --retriever configs/retrievers/bm25.yaml`.
- [x] BGE-M3 on core (GPU): `--retriever configs/retrievers/bge_m3.yaml`. Check truncation: how many pages exceed `max_length` tokens? Try 2048 if many do.
- [x] Check empty-markdown pages: how many, and which content types? (They are invisible to text retrievers, an RQ2 talking point.)

**Week 2**
- [x] RRF of best text run + best visual run: `vdrloc fuse --corpora core --systems bge_m3 colqwen2_5` (and with BM25).
- [x] RQ2 analysis: nDCG@10 by content type and query type for text vs. visual vs. fused (`metrics.json` → `ndcg@10_by_content_type`). Which types does fusion fix?
- [x] OCR word-match localization baseline for D: install Tesseract on Colab, run `vdrloc localize ... --baselines center random ocr` on `dev`.

**Presentation / report**
- [x] RQ2 figure: grouped bars of nDCG@10 per content type (text / visual / fused).
- [x] 10 qualitative examples where text and visual retrievers disagree.

Depends on: C's visual runs for fusion (Week 2).

---

## Member C: visual retrieval at scale (+ fine-tune stretch)

Code: `retrieval/late_interaction.py`, `retrieval/colpali.py`, `retrieval/cache.py`, `src/vdrloc/train/`

**Week 1**
- [x] Create the shared Drive folder `cs682-vdr/workspace` and share it with the team (see [COLAB.md](COLAB.md)). You are the only writer of `embeddings/`. *(Shared by link, view only; Editor access on request.)*
- [x] Time 100 pages of ColQwen2.5 on an L4 (`vdrloc retrieve --corpora dev ... --max-queries 5` and watch the progress bar); post pages/second and GB/page in DECISIONS.md. *(Done with `vdrloc bench` on an RTX 5070 Laptop GPU, not an L4.)*
- [x] ColSmol and ColQwen2.5 on `dev`. Sanity check against ViDoRe V3 Table 1: ColQwen2.5 on Computer Science reported 72.3 nDCG@10 (that table may average languages; within a few points is fine).

**Week 2**
- [x] ColQwen2.5, ColSmol, ColPali on all core corpora. Record index time, embedding MB per page, query latency (all in `metrics.json`).
- [x] Hand embeddings to D and E (they only read them). *(On Drive in `cs682-vdr/workspace/embeddings/`; see DECISIONS.md, 2026-11-29.)*

**Stretch (only if the Week 2 checkpoint is met)**
- [ ] `vdrloc train-lora --config configs/train/colsmol_lora.yaml` with `max_steps: 5` first; then a real run (start with ~4K examples).
- [ ] Evaluate the adapter with a retriever config pointing `checkpoint:` at the output folder: retrieval *and* RQ1 metrics, before vs. after.

Depends on: nothing. B, D and E depend on C's embeddings, so start early.

---

## Member D: localization (RQ1)

Code: `src/vdrloc/localization/`, `src/vdrloc/viz/`

**Week 1**
- [ ] Alignment check on real pages: `vdrloc localize --corpora dev --retriever configs/retrievers/colsmol.yaml --max-pairs 20 --overlays 20`. Hot cells should sit on query words. Do the same for ColQwen2.5 and ColPali (different grids). Post 3 overlays in the team chat.
- [ ] Compare heatmap methods `argmax`, `argmax_smooth`, `max`, `mean` on `dev`.

**Week 2**
- [ ] RQ1 on all core corpora for ColQwen2.5, ColPali, ColSmol, with center / random baselines (+ OCR from B). *(Dec 9, A: ColQwen2.5, ColPali and ColSmol on core done from the shared caches (`cache_only`); OCR baseline on dev only.)*
- [x] Break down by content type (Text, Table, Chart, Infographic, Image) using `localization_summary.json`. *(D's `rq1-report`, run by A on ColQwen2.5 core: `rq1_by_content_type.csv`.)*
- [x] Report `spatial_share`: how much of the MaxSim score comes from image patches at all? *(ColQwen2.5 0.87–0.89, ColSmol 0.63; see DECISIONS 2026-12-09.)*

**Presentation / report**
- [ ] Failure taxonomy from ~100 hand-inspected misses (e.g. hits the title instead of the value, hits a legend, hits a repeated header). *(Queue written: `rq1_failure_review.csv`; one systematic cause already found: the hottest cell is blank background, `rq1_blank_cells.csv`.)*
- [ ] RQ1 figure: Dice@oracle and pointing by content type, models vs. baselines, with the V3 reference lines (VLM 0.065–0.089, human 0.602).

Depends on: C's embeddings (can start on `dev` with ColSmol right away).

---

## Member E: zoom-in reranking (RQ3)

Code: `src/vdrloc/rerank/`

**Week 1**
- [x] Read `rerank/zoom.py` and run it on the synthetic corpus (`vdrloc smoke`, then the zoom tests).
- [x] First real run on `dev` with ColSmol: `vdrloc zoom --corpora dev --retriever configs/retrievers/colsmol.yaml --max-queries 50`.
- [x] Measure the cost: extra page encodings per query (= k) and seconds per query.

**Week 2 (tune on `dev` = computer_science ONLY)**
- [x] Grid search with ColQwen2.5: `weight` in {0.25, 0.5, 1.0}, `fraction` in {0.05, 0.1, 0.2}, `k` in {5, 10}, both crop strategies. Keep a table in `results/summary/zoom_dev_grid.csv`. Done offline from one k=10 run per (strategy, fraction): `vdrloc zoom-grid`.
- [x] Controls at the chosen setting: `--mode random`, and `--mode full --crop-retriever configs/retrievers/colqwen2_5_hires.yaml`. *(Dec 3: ColQwen2.5 at peak_window f=0.1 k=5 w=0.25; no system differs from the base on dev. `results/summary/zoom_dev_report_colqwen2_5.csv`.)*

**Presentation / report**
- [x] Best setting on `core_test` (hr, pharmaceuticals, finance_en) with significance vs. the base run, overall and for Table / Chart pages. *(Dec 3: nDCG@10 −0.021 / −0.022 / −0.029, all p < 0.01; random crops drop less. `results/summary/zoom_core_test_report_colqwen2_5_<corpus>.csv`.)*
- [x] Figure: page, heatmap, chosen crop, and the rank change for 3 examples.

Depends on: C's ColQwen2.5 runs on `dev` (use ColSmol until then); D's attribution code (done).

---

## Shared deliverables

| Deliverable | Owner | Due |
|---|---|---|
| Slides (10 min talk) | everyone, A assembles | Dec 3 |
| Report sections: intro / related work | A | Dec 12 |
| Data + setup | A, C | Dec 12 |
| RQ1 | D | Dec 12 |
| RQ2 | B | Dec 12 |
| RQ3 | E | Dec 12 |
| Limitations + conclusion | everyone | Dec 14 |
| Final proofread + submission | A | Dec 15 |
