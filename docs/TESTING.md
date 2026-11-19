# Testing

Tests protect the numbers in our report. A bug in a metric or in the patch-grid mapping would
silently change every result, so those parts are tested hardest.

## Layers

| Layer | Command | Needs | Runs in CI | Time |
|---|---|---|---|---|
| Unit tests | `make test` (= `pytest`) | CPU, no internet | yes | ~10 s |
| Smoke test | `vdrloc smoke` | CPU, no internet | yes | ~5 s |
| Network tests | `make test-network` (= `pytest -m network`) | internet; downloads ViDoRe V3 CS + ColSmol (~1.5 GB) | no | minutes |
| Real-data checks | commands in [EXPERIMENTS.md](EXPERIMENTS.md) on Colab | GPU | no | — |

`pytest` skips `network`, `slow` and `gpu` tests by default (see `pyproject.toml`). Select them with
`-m`, e.g. `pytest -m "network or slow"`.

## How the offline tests work

`src/vdrloc/data/synthetic.py` builds a tiny corpus of pages with words drawn at known positions
and queries that ask for words on one page. `src/vdrloc/retrieval/fake.py` is a fake ColPali that
gives each patch the embedding of the word under it. Together they behave like a perfect model, so
tests can assert exact outcomes: the right page ranks first, the heatmap peaks on the query words,
Dice beats the centre prior, zoom-in keeps the right page on top. No downloads, no GPU.

What is covered:

| Area | Tests | What they pin down |
|---|---|---|
| metrics | `test_retrieval_metrics.py` | nDCG / recall / MRR by hand and **against `ranx`**; missing queries score 0 |
| significance, fusion | `test_significance_and_fusion.py` | p = 1 for identical systems, small p for real gains, RRF by hand, multi-label breakdowns |
| retrievers | `test_retrievers.py` | chunked MaxSim equals brute force with ragged lengths; BM25 / dense / late interaction retrieve the right page; cache reuse |
| cache | `test_cache.py` | round trip, refusing a different model, resuming after a crash |
| localization | `test_localization.py` | heatmaps peak on the matching patch; argmax credit decomposes the score; cell ↔ pixel masks align; Dice / IoU / pointing by hand; best annotator; baselines |
| zoom, pipeline | `test_zoom_and_pipeline.py` | crops, controls, "full" mode reproduces base scores, the whole CLI smoke run |
| real data | `test_network.py` | the ViDoRe V3 schema we parse; ColSmol's grid matches its image tokens (32×32 on a 1700×2200 page) |

## Writing tests for your code

- One test file per module area; name tests after the behaviour (`test_missing_query_scores_zero`).
- Use the fixtures in `tests/conftest.py`: `corpus` (synthetic), `encoder` (fake), and the
  automatic temporary `$VDRLOC_HOME` (tests never write into your workspace).
- Prefer tiny hand-checkable inputs (a 3×4 grid, a 2-query run) and assert exact values.
- Anything that downloads gets `@pytest.mark.network`; anything over ~10 s gets `@pytest.mark.slow`;
  CUDA-only gets `@pytest.mark.gpu`.
- Fixed a bug? First add a test that fails without the fix.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main` and every pull request: install (CPU
PyTorch) → `ruff check` → `ruff format --check` → `pytest` with coverage → `vdrloc smoke`. A PR
can be merged only when this is green. Reproduce locally with `make check && vdrloc smoke`.

No `make` (e.g. Windows)? Run the commands from the `Makefile` directly:

```bash
pip install -e ".[dev]" && pre-commit install
ruff check src tests && ruff format --check src tests && pytest
```

## Checks on real data (do these when you produce results)

- Overlays for 20 pairs before trusting any RQ1 number (hot cells on query words?).
- ColQwen2.5 on computer_science near V3's 72.3 nDCG@10.
- BM25 should be clearly worse than ColQwen2.5 on average (V3: 20.3 vs. 51.9 averaged over its corpora).
- Zoom-in `--mode full` with the same retriever as crop encoder must reproduce the base ranking.
