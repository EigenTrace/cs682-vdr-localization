# Member C handoff: finish the runs on an RTX 5070 laptop

State as of 2026-11-28, about 20:00 (US Eastern). Branch: `c/visual-retrieval-cost` (no pull
request yet). Member C's tasks are in [TASKS.md](TASKS.md#member-c-visual-retrieval-at-scale--fine-tune-stretch).

> **Out of date.** This was the note for moving work to the RTX 5070 laptop. Since it was written:
> the 100-page timing and both `dev` runs are done there (ColQwen2.5 passes the sanity check), and
> ColQwen2.5 needs `--set low_vram=true encode_batch=32 page_batch=64` on that card, **not** the
> `encode_batch=1` commands below. The `core` runs and the Drive upload are not finished. Current
> results are in [DECISIONS.md](DECISIONS.md) and `results/summary/`.

## Rules

- Commit and push to `c/visual-retrieval-cost` only. Never push to `main`. Do not open or merge a
  pull request unless Member C asks.
- No AI attribution in commit messages or pull requests (no `Co-Authored-By`, no "Generated with").
- Never commit embeddings, runs, weights, tokens or large outputs. Only small tables go in
  `results/summary/`.
- Do not loosen the sanity check to make a run pass. Find the cause.
- Ask before anything others can see (sharing the Drive folder, opening a PR) and before spending
  money (compute units, subscriptions).
- Do not edit other members' areas (`dense_text.py`, `fusion.py`, `localization/`, `rerank/`).

## Done and pushed

| Change | Why |
|---|---|
| `dtype: auto` supports Intel XPU (fp16) | used for ColSmol on the other laptop |
| Resume-safe cost fields in `metrics.json` | `index_seconds` was near zero after a resumed run |
| `vdrloc bench` | times N pages without touching a run, `metrics.json` or the cache |
| NaN / inf checks in the cache and in ranking; cache records `dtype` | see below |
| `vdrloc check-cache` | verify caches before D and E use them |
| Colab: uninstall `torchao` (notebooks, [COLAB.md](COLAB.md)) | Colab's 0.10.0 breaks adapter loading |
| `notebooks/c-visual-retrieval.ipynb` | Colab version of these runs |

## The fp16 problem (read before running anything)

On a free Colab T4, ColQwen2.5 on `dev` in **fp16** scored **10.69** nDCG@10 (V3 Table 1: 72.3).
All 253 adapter modules had loaded, so weight loading was not the cause. 9 of 1,360 cached pages
held NaN / inf, and `torch.topk` ranks NaN above every real score. On the same 20 queries over 164
pages, fp16 scored 0.571 with 2 broken pages and bf16 0.927 with none (subset numbers, not
comparable with full-corpus ones). An earlier commit on this branch made `auto` pick fp16 on a T4;
a later commit reverts it. Details: [DECISIONS.md](DECISIONS.md).

The RTX 5070 supports bf16 natively, so `dtype: auto` should pick `bfloat16`. Check the load
message says `torch.bfloat16`.

## Measured so far

| What | Hardware | Result |
|---|---|---|
| ColQwen2.5 `bench`, 20 pages, bf16 (emulated) | Tesla T4 | 0.19 pages/s |
| ColQwen2.5 `bench`, 100 pages, fp16 | Tesla T4 | 0.96 pages/s, 0.1872 MB/page, 755 tokens/page, 9.14 GB peak. **Do not report: fp16 is broken** |
| ColSmol `dev` retrieval, fp16 | Intel Arc A370M (other laptop) | **done** (19:55): nDCG@10 0.6123, 215 queries, `check-cache` PASS, 0.10 pages/s, 0.28 MB/page ([DECISIONS.md](DECISIONS.md)) |
| ColQwen2.5 `dev` retrieval, bf16 | Tesla T4 | still running (backup for the sanity check); score unknown |

The Colab account has no subscription or compute units, so an L4 was not available.
The broken Colab outputs were moved to `_invalid_fp16/` inside the shared Drive workspace by the
bf16 rerun. Nobody should use them.

## Setup (Windows PowerShell, Python 3.11, about 30 GB free to be safe)

```powershell
git clone -b c/visual-retrieval-cost https://github.com/EigenTrace/cs682-vdr-localization.git
cd cs682-vdr-localization      # if already cloned: git switch c/visual-retrieval-cost; git pull
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1   # blocked? Set-ExecutionPolicy -Scope Process RemoteSigned
pip install -e ".[dev,models]"
pre-commit install
# the line above can leave a CPU-only PyTorch (it did on the other laptop); install the CUDA build
pip install --force-reinstall --no-deps torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
pip check
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30, torch.cuda.is_bf16_supported())"
ruff check src tests; ruff format --check src tests; pytest -q; vdrloc smoke
```

If `torch==2.13.0` no longer matches what pip installed, use the same version number pip chose, from
the CUDA index. If pip reports missing dependencies after the `--no-deps` step, install them.
Large files go to `./workspace` (git-ignored); set `$env:VDRLOC_HOME` to put them elsewhere (use
the same value in every terminal). Keep the laptop plugged in and stop it from sleeping.

This setup has **not** been tested on the 5070. The 8 GB of GPU memory is the main unknown, hence
`encode_batch=1 page_batch=64`. If memory runs out, report the error; do not switch to fp16.

## Runs, in this order

**1. Time 100 pages (Week 1).** Try 20 pages first and read `hours_core`.

```powershell
vdrloc bench --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --pages 20 --set encode_batch=1
vdrloc bench --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --pages 100 --set encode_batch=1
```

Record pages/s, MB/page, peak GPU memory, GPU name, dtype and batch size in `DECISIONS.md`. Tick
the "(C) Measured ColQwen2.5 throughput" open item only with a note that it is an RTX 5070, not the
L4 the task names.

**2. Sanity check (gate).**

```powershell
vdrloc retrieve --corpora dev --retriever configs/retrievers/colqwen2_5.yaml --set encode_batch=1 page_batch=64
vdrloc check-cache --corpora dev --systems colqwen2_5
```

Needs 215 queries, `ndcg@10` within 5 points of 72.3 (0.673 to 0.773) and `check-cache` PASS. The
V3 table may average languages, so a few points of difference is expected. **If it fails, stop.**

**3. ColSmol on `dev` (Week 1), then everything on `core` (Week 2).** One command at a time; stop at
the first failure. Rerunning a command resumes from the last saved 256-page shard.

```powershell
vdrloc retrieve --corpora dev  --retriever configs/retrievers/colsmol.yaml    --set encode_batch=1 page_batch=64
vdrloc retrieve --corpora core --retriever configs/retrievers/colqwen2_5.yaml --set encode_batch=1 page_batch=64
vdrloc retrieve --corpora core --retriever configs/retrievers/colsmol.yaml    --set encode_batch=1 page_batch=64
vdrloc retrieve --corpora core --retriever configs/retrievers/colpali.yaml    --set encode_batch=1 page_batch=64
vdrloc check-cache --corpora core --systems colqwen2_5 colsmol colpali
vdrloc summarize --corpora core
```

ColSmol and ColPali have no published number here to gate on, and ColPali has not been loaded on
any machine yet. A score far below ColQwen2.5, or near zero, deserves a look at the cache and at
overlays (`vdrloc localize --corpora dev --retriever <yaml> --max-pairs 20 --overlays 20`) before
it is trusted. `metrics.json` already records index time, MB/page and query latency.

`summarize` rewrites the CSVs from the runs in the current workspace only, so check that it will not
drop teammates' committed rows (`git diff results/summary`).

## Finish

1. Record results and hardware in `DECISIONS.md`; commit `results/summary/retrieval.csv` with an
   `exp:` message. Report real numbers, including anything that failed.
2. Upload `workspace/embeddings/<system>/<corpus>/` and `workspace/results/<corpus>/<system>/` to
   the same paths under `cs682-vdr/workspace` on Google Drive (Member C's Google account owns it).
   Only Member C writes `embeddings/`.
3. Team access to the `cs682-vdr` folder: since 2026-11-28 anyone with the link can view it (link
   in [COLAB.md](COLAB.md)). Teammates who need to write results still need Editor access, which
   Member C grants.
4. Tell D and E: the caches record their dtype. On a machine whose `auto` differs (CPU, Mac), they
   must add `--set dtype=bfloat16`. They should never delete a shared cache.
5. Open a pull request only when Member C asks.

**Stretch (LoRA):** only if the Week 2 checkpoint is met.
