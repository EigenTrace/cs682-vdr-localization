# Running on Google Colab

Real models need a GPU; we use Colab. Development and unit tests run on any laptop CPU.

## Which runtime

| Runtime | Memory | bf16 | Use it for |
|---|---|---|---|
| **L4** (Colab Pro) | 24 GB (≈22.5 usable) | yes | ColQwen2.5, ColPali, BGE-M3, zoom-in: the default |
| A100 (Colab Pro, when available) | 40/80 GB | yes | same, faster; bigger `encode_batch` |
| T4 (free) | 16 GB | emulated | ColSmol, BM25, BGE-M3, analysis. ColQwen2.5 **breaks in fp16** (NaN pages, see DECISIONS.md); `dtype: auto` uses emulated bf16, which is slower |

Runtime → Change runtime type → L4. Check with `!nvidia-smi`. Rates recorded in March 2026: L4
≈1.7 compute units/hour; $10 buys 100 units (≈58 L4-hours). The whole project needs roughly
10–20 L4-hours; Member C posts measured numbers in [DECISIONS.md](DECISIONS.md).

## The shared workspace on Google Drive

**Folder: [cs682-vdr](https://drive.google.com/drive/folders/1sLo24QjwYKP_fQY5sX_xd90yIHSJGgUo)** (owned by Member C). Anyone with the link can **view** it. To write
your own `results/` (step 2 below, and any run with `VDRLOC_HOME` on this folder) you need Editor
access: use *Request editor access* in Drive.

Encoding pages is the expensive step, so it happens **once** and everyone reuses the results.

1. Member C owns the `cs682-vdr` folder linked above and grants Editor access on request.
2. Everyone else: in Drive, open *Shared with me* → right-click `cs682-vdr` → **Organize → Add
   shortcut** → *My Drive*. Now the same path works for all of us:
   `/content/drive/MyDrive/cs682-vdr/workspace`.
3. Ownership: only the area owner writes into a folder (C writes `embeddings/`; each person writes
   `results/<corpus>/<their systems>`). Two sessions writing the same cache at once can corrupt the
   manifest.

### Without Editor access: read the shared embeddings, write to your own folder

The embeddings and your outputs do not have to live in the same place. `VDRLOC_EMBEDDINGS` points
at the shared (view-only) embeddings; `VDRLOC_HOME` at a folder you own, where runs, metrics and
figures go:

```python
os.environ["VDRLOC_EMBEDDINGS"] = "/content/drive/MyDrive/cs682-vdr/workspace/embeddings"  # read
os.environ["VDRLOC_HOME"] = "/content/drive/MyDrive/vdr-mine"  # write
```

A complete cache is only read (`localize`, `zoom` and a repeated `retrieve` encode nothing), so
view-only access is enough. Use the same `dtype` the cache was built with (bf16: `auto` on an L4 or
A100; on a CPU add `--set dtype=bfloat16`). Member A then collects everyone's
`results/<corpus>/<system>/` folders into one workspace for `vdrloc summarize` and `vdrloc table`
(see `notebooks/a-integration.ipynb`).

## Setup cells (also in `notebooks/00_colab_quickstart.ipynb`)

**1. A GitHub token, only to push.** The repository is public, so cloning needs no token. To push
from Colab: GitHub → Settings → Developer settings → **Fine-grained tokens** → Generate. Repository
access: *Only select repositories* → `cs682-vdr-localization`; Permissions → *Contents: Read and
write*. In Colab, click the key icon (Secrets) → add `GITHUB_TOKEN` with the token, enable notebook
access. Never paste a token into a cell or commit it. (While the repository was private, every
team notebook cloned with this token; `a-integration`, `c-visual-retrieval` and the BGE-M3
notebook still do.)

**2. Every session:**

```python
from google.colab import drive, userdata
import os

drive.mount("/content/drive")
os.environ["VDRLOC_HOME"] = "/content/drive/MyDrive/cs682-vdr/workspace"  # shared, persistent
# Not on the team? Use a folder of your own instead, e.g. /content/drive/MyDrive/vdrloc/workspace
# Optional: os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

```bash
%%bash
if [ ! -d /content/repo ]; then
  git clone -q https://github.com/EigenTrace/cs682-vdr-localization.git /content/repo
fi
cd /content/repo && git pull -q --rebase
pip install -q -e ".[models]"
pip uninstall -y -q torchao   # see "Known problem" below
vdrloc smoke
```

**Known problem (seen 2026-11-28):** Colab preinstalls `torchao` 0.10.0, which current `peft`
rejects with `ImportError: Found an incompatible version of torchao` as soon as a ColPali,
ColQwen2.5 or ColSmol adapter is loaded. This project does not use `torchao`, so uninstall it.
`vdrloc smoke` does not catch it (it loads no real model).

To run someone's branch: `cd /content/repo && git fetch origin && git switch c/colqwen-runs`.

**Hugging Face cache.** By default datasets and model weights download to the Colab disk each
session (fast; about 2–4 minutes for ColQwen2.5 plus a corpus). Putting `HF_HOME` on Drive avoids
re-downloading but makes reads slower; prefer the default unless downloads become a problem.

## Disconnects and long jobs

- Page embeddings are written in shards of 256 pages. If the runtime dies, run **the same command
  again**: finished shards are skipped.
- Keep the browser tab open; Colab disconnects idle sessions. For long encodes, run one corpus per
  command so each finishes in under an hour.
- Out of GPU memory? Lower `encode_batch` (`--set encode_batch=2`) or `page_batch` for scoring.
- Out of RAM when loading embeddings? Load one corpus at a time (the CLI already does).

## Committing from Colab

It is simpler to edit code locally, push, and `git pull` in Colab. If you must commit from Colab:

```bash
%%bash
cd /content/repo
git config user.name "Your Name" && git config user.email "you@example.com"
git switch -c e/zoom-grid            # never commit to main
git add configs/ results/summary/
git commit -m "exp(rerank): zoom grid on dev"
git push -u origin e/zoom-grid
```

Then open the pull request on GitHub. Notebooks: save them under `notebooks/<letter>-<topic>.ipynb`
and clear outputs before committing (the pre-commit hook strips them when you commit locally).
