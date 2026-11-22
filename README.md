# Do Visual Document Retrievers Know Where the Answer Is?

**Evidence localization and zoom-in reranking on ViDoRe V3** · UMass Amherst COMPSCI 682 (Fall 2026) final project

Late-interaction retrievers such as ColPali rank PDF pages by matching query tokens to image
patches. We test whether those patch matches land on the part of the page that actually holds the
answer, using the human evidence boxes in [ViDoRe V3](https://arxiv.org/abs/2601.08620), and whether
"zooming in" on that region improves ranking.

| | Research question | Checked against | Main metric |
|---|---|---|---|
| **RQ1** | Do retriever heatmaps fall inside the human evidence boxes? | evidence boxes | pointing accuracy, zone Dice |
| **RQ2** | Where do image retrievers beat or lose to text retrievers (by content and query type), and does rank fusion help? | page relevance | nDCG@10 |
| **RQ3** | Does re-encoding the hottest region of each top page improve ranking? | page relevance | nDCG@10 |

```mermaid
flowchart LR
    Q[Text query] --> R[Retriever<br/>ColQwen2.5 · ColPali · ColSmol<br/>BM25 · BGE-M3]
    R --> P[Ranked pages]
    R --> H[Patch heatmap<br/>per page]
    H --> Z[Zoom-in reranking<br/>crop · re-encode · re-score]
    Z --> P
    P -->|RQ2, RQ3| L1[(Human page relevance<br/>nDCG@10)]
    H -->|RQ1| L2[(Human evidence boxes<br/>pointing · Dice)]
```

---

## Quickstart

**Local (laptop, CPU is fine for development):**

```bash
git clone https://github.com/EigenTrace/cs682-vdr-localization.git
cd cs682-vdr-localization
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make install          # package + dev tools + git hooks   (no make? see docs/TESTING.md)
vdrloc smoke          # whole pipeline on a synthetic corpus, offline, ~5 s
make check            # lint + unit tests: exactly what CI runs
```

**Colab (real models need a GPU):** open
[`notebooks/00_colab_quickstart.ipynb`](notebooks/00_colab_quickstart.ipynb) and follow
[docs/COLAB.md](docs/COLAB.md). In short: L4 runtime, mount Drive, set `VDRLOC_HOME` to the shared
Drive folder, clone with a GitHub token from Colab Secrets, `pip install -e ".[models]"`.

**First real commands:**

```bash
vdrloc stats --corpora core                                          # what is in the data
vdrloc retrieve --corpora core --retriever configs/retrievers/bm25.yaml   # simple baseline (CPU)
vdrloc retrieve --corpora dev  --retriever configs/retrievers/colsmol.yaml
vdrloc localize --corpora dev  --retriever configs/retrievers/colsmol.yaml --overlays 20
vdrloc summarize --corpora core                                      # -> results/summary/*.csv
```

Every command is described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md); `vdrloc <command> --help`
lists all options.

---

## Team and roles

Five people, one owner per area. Owners write the code and run the experiments for their area,
and review each other's pull requests. Full task lists with checkboxes: **[docs/TASKS.md](docs/TASKS.md)**.

| Member | Area | Owns (code) | Delivers |
|---|---|---|---|
| **A** — Linfeng Lyu  | Data, evaluation, integration | `vdrloc/data`, `vdrloc/eval`, CI, `results/summary` | data stats, metric + significance tables, report editing |
| **B** - David Makarovsky| Text baselines and fusion (RQ2) | `retrieval/bm25.py`, `dense_text.py`, `fusion.py`, OCR baseline | BM25, BGE-M3, RRF runs; per-type failure analysis |
| **C** - Parthav Elangovan | Visual retrieval at scale (+ fine-tune stretch) | `retrieval/late_interaction.py`, `colpali.py`, `cache.py`, `vdrloc/train` | ColSmol / ColQwen2.5 / ColPali runs and embedding cache; V3 sanity check; cost numbers |
| **D** - Junyun Huang | Localization (RQ1) | `vdrloc/localization`, `vdrloc/viz` | heatmap methods, Dice / pointing results, overlays, failure taxonomy |
| **E** - Yi Su | Zoom-in reranking (RQ3) | `vdrloc/rerank` | tuning on the dev corpus, controls, results on held-out corpora |

Write your name and GitHub handle in the table above in your first pull request.

## Timeline (today: Nov 19 · final report due Dec 15)

| Checkpoint | Date | Done when |
|---|---|---|
| Setup | Sun Nov 22 | everyone has run `vdrloc smoke` and merged one small PR |
| Week 1 | Wed Nov 25 | BM25 + BGE-M3 on core; ColSmol + ColQwen2.5 on `dev`; V3 sanity number; RQ1 on `dev`; zoom prototype |
| Week 2 | Wed Dec 2 | all core runs + fusion + significance; RQ1 on core with baselines; zoom tuned on `dev`; slide draft |
| Presentation | Dec 3–10 | slides from `results/summary`; RQ3 on held-out corpora |
| Results freeze | Sat Dec 12 | no new experiments; only figures and writing |
| Final report | Tue Dec 15 | 8-page report submitted |

The schedule is tight. The LoRA fine-tune is a **stretch goal**: start it only if the Week 2
checkpoint is met.

---

## How we work with Git

The short version (details, conflict resolution and review checklist: [CONTRIBUTING.md](CONTRIBUTING.md)):

```bash
# 1. Start from an up-to-date main
git switch main
git pull --rebase

# 2. One branch per task:  <member letter>/<short-topic>
git switch -c b/bm25-baseline

# 3. Change code, then check it the same way CI will
make check            # = ruff lint + format check + unit tests

# 4. Commit small, focused changes (pre-commit hooks run automatically)
git add -p
git commit -m "feat(retrieval): BM25 baseline over page markdown"

# 5. Push and open a pull request on GitHub
git push -u origin b/bm25-baseline
#    -> GitHub shows "Compare & pull request". Fill in the template, request 1 reviewer.

# 6. Main moved while you worked? Rebase, re-check, push again
git fetch origin && git rebase origin/main
make check && git push --force-with-lease

# 7. After approval + green CI: "Squash and merge", delete the branch, then:
git switch main && git pull --rebase && git branch -d b/bm25-baseline
```

Rules: never push directly to `main`; every PR needs one approving review and a green CI run; never
commit data, embeddings, model weights or tokens (`.gitignore` and pre-commit hooks guard against
the common cases).

---

## Repository layout

| Path | What lives there |
|---|---|
| `src/vdrloc/data/` | corpus registry (`corpora.py`), ViDoRe V3 loader, synthetic test corpus |
| `src/vdrloc/retrieval/` | BM25, dense text, late interaction (MaxSim), embedding cache, RRF, fake model |
| `src/vdrloc/localization/` | heatmaps from MaxSim, page geometry, Dice / pointing metrics, baselines |
| `src/vdrloc/rerank/` | zoom-in reranking and its controls |
| `src/vdrloc/eval/` | nDCG / recall / MRR, randomization tests, per-type breakdowns |
| `src/vdrloc/viz/` | heatmap overlays |
| `src/vdrloc/train/` | LoRA fine-tuning starter (stretch goal) |
| `src/vdrloc/pipeline.py`, `cli.py` | experiment steps and the `vdrloc` command |
| `configs/` | one YAML per retriever; training config |
| `tests/` | unit tests (offline), smoke test, opt-in network tests |
| `notebooks/` | thin Colab notebooks that call the package |
| `docs/` | data, Colab, experiments, testing, tasks, decision log |
| `results/summary/` | small CSV tables for the report (the only results we commit) |

Large files go to `$VDRLOC_HOME` (default `./workspace`, on Colab the shared Drive folder):
embeddings, run files, per-query metrics and figures.

## Documentation

- [docs/TASKS.md](docs/TASKS.md): who does what, with checklists and dependencies
- [docs/DATA.md](docs/DATA.md): getting ViDoRe V3, what each field means, caveats
- [docs/COLAB.md](docs/COLAB.md): GPU runtime, Drive, tokens, sessions that disconnect
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): commands per research question, outputs, protocol
- [docs/TESTING.md](docs/TESTING.md): test layers, running tests, writing new ones, CI
- [docs/DECISIONS.md](docs/DECISIONS.md): decisions and why (add to it when you change the plan)
- [CONTRIBUTING.md](CONTRIBUTING.md): Git workflow in detail, code style, review checklist

## Key references

ColPali (Faysse et al., ICLR 2025) · ColBERT (Khattab & Zaharia, SIGIR 2020) · ViDoRe V3 (Loison
et al., ACL 2026) · Light-ColPali (Ma et al., 2025) · RRF (Cormack et al., SIGIR 2009) · pointing
game (Zhang et al., ECCV 2016). Full list in the project proposal.
