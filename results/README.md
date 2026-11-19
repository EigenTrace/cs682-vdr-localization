# Results

Only small, final tables live in git, in `results/summary/` (CSV, JSON or Markdown, each well
under 1 MB). Everything else (runs, per-query metrics, embeddings, figures) is in
`$VDRLOC_HOME` (the shared Drive folder) and is regenerated from configs.

Update the summary tables with:

```bash
vdrloc summarize --corpora core
```

| File | Produced by | Used in |
|---|---|---|
| `summary/retrieval.csv` | `vdrloc summarize` | main results table (RQ2, RQ3) |
| `summary/localization.csv` | `vdrloc summarize` | RQ1 table |
| `summary/data_stats.md` | Member A (from `vdrloc stats`) | Data section |
| `summary/zoom_dev_grid.csv` | Member E | RQ3 tuning appendix |
