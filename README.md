# Do Visual Document Retrievers Know Where the Answer Is?

[![CI](https://github.com/EigenTrace/cs682-vdr-localization/actions/workflows/ci.yml/badge.svg)](https://github.com/EigenTrace/cs682-vdr-localization/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Evidence localization, rank fusion and zoom-in reranking on ViDoRe V3.**
UMass Amherst COMPSCI 682 (Fall 2026) final project by Linfeng Lyu, David Makarovsky, Parthav
Elangovan, Junyun Huang and Yi Su.

Visual document retrievers such as ColPali rank PDF pages from screenshots instead of extracted
text, by matching every query token to small patches of the page image. Because the page score is
built from those patch matches, every ranking comes with a free heatmap, and the ColPali authors show
such maps as explanations of where the answer is. We test that claim against the human evidence
boxes in [ViDoRe V3](https://aclanthology.org/2026.acl-long.755/) on 4 corpora, 7,725 pages and
1,206 English queries.

<p align="center">
  <img src="results/summary/figures/rq1_examples.png" width="92%"
       alt="Two document pages with a green human evidence box and a ColQwen2.5 heatmap. On the left the heat falls inside the box; on the right it falls on a bullet list above the box.">
  <br><sub>ColQwen2.5 heatmaps on two computer-science pages. Green: human evidence box. Colour: heatmap
  (red = hottest). Orange dashes: the crop that zoom-in reranking would re-encode.</sub>
</p>

## Findings

| | Question | Answer |
|---|---|---|
| **RQ2** | Do image retrievers rank pages better than text retrievers, and does fusing them help? | **Yes, with a strong model.** ColQwen2.5 reaches 65.5 nDCG@10 against 54.9 for BM25, and wins on every corpus (largest gain on tables). Equal-weight rank fusion with a text ranking *lowers* it to 63.7. |
| **RQ1** | Do the patches behind a page's score fall inside the human evidence box? | **Mostly not.** Taken as is, ColQwen2.5's hottest patch lands in the evidence less often than the page centre does, on every corpus. In 67–80% of pairs that patch is **blank background**, where many query tokens park their best match. Ignoring blank patches, all three retrievers point at the evidence 46–76% of the time. |
| **RQ3** | Does re-encoding the hottest region of each top page improve ranking? | **No.** It lowers nDCG@10 by 2.1–2.9 points on the held-out corpora, about as much as cropping a random region of the same size. |

In one sentence: **visual retrievers are good at finding the right page, but their patch maps do not
show where on the page the answer is, so they cannot be used to highlight or zoom in on it.**

---

## Results

All numbers come from the files in [`results/summary/`](results/summary/README.md). Computer science
(C.S.) is the development corpus; every setting that was tuned was tuned there and frozen before the
other three corpora were run.

### RQ2: text vs. visual retrieval

nDCG@10 × 100 ([`main_table.md`](results/summary/main_table.md)). ↑ / ↓: significantly better /
worse than BM25 on that corpus (paired randomization test, Holm-corrected per corpus, p < 0.05).

| System | C.S. | HR | Pharma. | Fin. (EN) | Mean |
|---|---:|---:|---:|---:|---:|
| BM25 | 63.9 | 49.4 | 55.4 | 50.7 | 54.9 |
| BGE-M3 | 63.4 | 45.2 | 54.7 | 41.4↓ | 51.2 |
| ColSmol-256M | 61.0 | 49.6 | 54.4 | 54.5 | 54.9 |
| ColPali | 72.2↑ | 53.4 | 59.1↑ | 45.6↓ | 57.6 |
| **ColQwen2.5** | **77.1↑** | **60.2↑** | **63.2↑** | **61.7↑** | **65.5** |
| RRF(BM25, ColQwen2.5) | 73.9↑ | 59.5↑ | 61.5↑ | 60.0↑ | 63.7 |
| RRF(BGE-M3, ColQwen2.5) | 73.3↑ | 55.6↑ | 61.2↑ | 55.7↑ | 61.5 |
| RRF(BGE-M3, ColSmol-256M) | 65.1 | 51.5 | 58.5↑ | 52.0 | 56.8 |

- Reading the image only pays off with a strong model: ColSmol ties BM25, and ColPali loses on the
  finance annual reports.
- BGE-M3 is held back by truncation: 44% of finance pages exceed the 1,024 tokens it was run with.
- Fusion helps the weak ColSmol (+1.9) but lets BM25's mistakes into ColQwen2.5's ranking.

<p align="center"><img src="results/summary/figures/rq2_by_content_type.png" width="70%"
  alt="Bar chart of nDCG@10 by content type of the relevant pages; ColQwen2.5 is highest in every group, with the largest lead on tables."></p>

### RQ1: does the heatmap point at the evidence?

**Pointing** asks whether the hottest heatmap cell falls inside a human evidence box. We report it as
the map comes, and with **blank cells ignored**: a cell is blank if more than 90% of its pixels are
near-white, decided from the page image alone, with no labels
([`rq1_blank_cells.csv`](results/summary/rq1_blank_cells.csv)).

| Pointing: as is / blank cells ignored (hottest cell blank) | C.S. | HR | Pharma. | Fin. (EN) |
|---|---|---|---|---|
| ColSmol | 0.46 / 0.52 (42%) | 0.43 / 0.58 (46%) | 0.71 / 0.76 (28%) | 0.37 / 0.53 (51%) |
| ColPali | 0.34 / 0.46 (57%) | 0.36 / 0.55 (52%) | 0.55 / 0.73 (62%) | 0.22 / 0.52 (70%) |
| ColQwen2.5 | 0.24 / 0.52 (76%) | 0.27 / 0.61 (68%) | 0.54 / 0.75 (67%) | 0.18 / 0.52 (80%) |
| Page centre (baseline) | 0.35 | 0.44 | 0.79 | 0.26 |
| Random (baseline) | 0.19 | 0.28 | 0.57 | 0.17 |

On C.S., highlighting the question's own words found by OCR scores 0.59, more than any heatmap.

<p align="center"><img src="results/summary/figures/rq1_models_pointing.png" width="95%"
  alt="Four dumbbell charts, one per corpus. For each retriever a light dot shows pointing as is and a dark dot shows pointing with blank cells ignored. The dark dots cluster together; the light dots are lowest for ColQwen2.5."></p>

The better the retriever ranks pages, the worse its raw map points, and the order follows how often
its hottest cell is blank. Blank cells act as catch-alls: a median of 6–7 query tokens take their
best match on that one empty cell.

<p align="center"><img src="results/summary/figures/rq1_blank_peak_example.png" width="70%"
  alt="A textbook page with a green evidence box. The hottest cell, outlined in red, is empty space just below the box; the hottest cell with text, outlined in blue, is inside the box."></p>

> **Caveat.** We designed the blank-cell analysis after seeing the C.S. numbers and applied it
> unchanged to the other corpora. It explains the failure; it is not a tuned method.

### RQ3: zoom-in reranking

Each of the top-5 pages is re-scored as $s'(q,d) = s(q,d) + 0.25 \cdot s\big(q, \mathrm{crop}(d)\big)$,
where the crop is a window around the peak of the smoothed heatmap, re-encoded at higher resolution.
Change in nDCG@10 × 100 against ColQwen2.5 alone (p from the paired randomization test):

| Corpus | ColQwen2.5 | + heatmap crop | + random crop of the same size |
|---|---:|---:|---:|
| C.S. (dev) | 77.1 | −0.2 (p = 0.76) | −0.8 (p = 0.19) |
| HR | 60.2 | −2.1 (p = 0.007) | −1.4 (p = 0.036) |
| Pharma. | 63.2 | −2.2 (p < 0.001) | −1.8 (p = 0.003) |
| Fin. (EN) | 61.7 | −2.9 (p < 0.001) | −1.2 (p = 0.057) |

Re-encoding the whole C.S. page at twice the resolution changes it by −0.2. The smoothed peak that
places each crop is a blank cell in 67–79% of relevant pairs, which fits heatmap crops doing no better
than random ones.

<p align="center"><img src="results/summary/figures/rq3_zoom_dev.png" width="80%"
  alt="Two line charts of the change in nDCG@10 against crop size on the development corpus; all peak-window settings are at or below zero."></p>

---

## How it works

A late-interaction retriever encodes a page into one 128-dimensional vector per image patch
$\mathbf{d}_j$ and a query into one vector per token $\mathbf{q}_i$, and scores the page with MaxSim:

$$s(q,d) = \sum_i \max_j \; \mathbf{q}_i \cdot \mathbf{d}_j .$$

Crediting each token's best match to its patch splits the score over the page grid. That is the
heatmap we evaluate:

$$H(c) = \sum_{i \,:\, j^\ast(i) = c} \mathbf{q}_i \cdot \mathbf{d}_c, \qquad j^\ast(i) = \arg\max_j \mathbf{q}_i \cdot \mathbf{d}_j .$$

```mermaid
flowchart LR
    D[(ViDoRe V3<br/>pages · queries · qrels · boxes)] --> R
    R["Retrievers<br/>BM25 · BGE-M3<br/>ColSmol · ColPali · ColQwen2.5"] --> RUN[Ranked pages<br/>run.trec]
    R --> C[(Embedding cache<br/>per page, per query)]
    RUN --> F[Reciprocal rank fusion]
    F --> RUN
    C --> H[Patch heatmaps<br/>argmax · max · smoothed]
    H --> Z[Zoom-in reranking<br/>crop · re-encode · re-score]
    Z --> RUN
    RUN -->|RQ2 · RQ3| E1["nDCG@10 · recall<br/>randomization tests"]
    H -->|RQ1| E2["Pointing · Dice<br/>vs. centre, random, OCR"]
```

The code is one Python package, `vdrloc`, with one command per experiment step. Page embeddings are
computed once on a GPU and cached; everything after that (fusion, heatmaps, localization metrics)
runs on a CPU from the cache. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) walks through the modules
and data flow.

---

## Reproduce

```bash
git clone https://github.com/EigenTrace/cs682-vdr-localization.git
cd cs682-vdr-localization
python -m venv .venv && source .venv/bin/activate
make install          # package + dev tools; CPU is enough
vdrloc smoke          # whole pipeline on a synthetic corpus, offline, a few seconds
make check            # lint + unit tests (what CI runs)
```

Real retrievers need `pip install -e ".[models]"` and a GPU (an L4 on Colab is enough; see
[docs/COLAB.md](docs/COLAB.md)). The main runs:

```bash
vdrloc stats    --corpora core                                            # dataset statistics
vdrloc retrieve --corpora core --retriever configs/retrievers/bm25.yaml        # CPU
vdrloc retrieve --corpora core --retriever configs/retrievers/colqwen2_5.yaml  # GPU, fills the cache
vdrloc fuse     --corpora core --systems bm25 colqwen2_5
vdrloc localize --corpora core --retriever configs/retrievers/colqwen2_5.yaml \
    --set cache_only=true --methods argmax argmax_smooth max --baselines center random
vdrloc zoom     --corpora core --retriever configs/retrievers/colqwen2_5.yaml \
    --crop-strategy peak_window --fraction 0.1 --k 5 --weight 0.25   # the frozen RQ3 setting
vdrloc summarize --corpora core
vdrloc table    --corpora core --systems bm25 bge_m3 colqwen2_5 --baseline bm25
```

`--set cache_only=true` reads pages and queries from an existing embedding cache and never loads the
model, so RQ1 runs on a laptop once someone has encoded the pages. Every command, its options and its
outputs are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md); `vdrloc <command> --help` lists the flags.

## Repository layout

| Path | Contents |
|---|---|
| [`src/vdrloc/`](src/vdrloc) | the package: data, retrieval, localization, rerank, eval, viz, CLI ([architecture](docs/ARCHITECTURE.md)) |
| [`configs/retrievers/`](configs/retrievers) | one YAML per retriever (checkpoint, dtype, token budget) |
| [`results/summary/`](results/summary/README.md) | every committed result table and figure |
| [`scripts/`](scripts) | analysis and figure scripts that read `results/summary/` or the caches |
| [`notebooks/`](notebooks) | thin Colab notebooks that call the package |
| [`tests/`](tests) | offline unit tests, a smoke test, opt-in network tests |
| [`docs/`](docs) | data notes, experiments, decision log, Colab and testing guides |

## Data

We use the four public ViDoRe V3 corpora *computer_science*, *hr*, *pharmaceuticals* and
*finance_en* ([data notes](docs/DATA.md)). The loader downloads them from the Hugging Face Hub
(`vidore/vidore_v3_<corpus>`) on first use; this repository contains no page images. ViDoRe V3 is
released by its authors under a commercially permissive license. See their paper for its terms and
annotation protocol.

## Team

| Member | Role |
|---|---|
| Linfeng Lyu ([@EigenTrace](https://github.com/EigenTrace)) | Project codebase; data, evaluation and integration; RQ1 analysis across retrievers; poster |
| David Makarovsky ([@davidmakarovsky](https://github.com/davidmakarovsky)) | Text baselines (BM25, BGE-M3), rank fusion and subgroup analysis, OCR baseline, report draft |
| Parthav Elangovan ([@Asphar0057](https://github.com/Asphar0057)) | Visual retrieval at scale: ColSmol, ColQwen2.5 and ColPali runs, shared embedding caches |
| Junyun Huang ([@AdrianHuang2002](https://github.com/AdrianHuang2002)) | RQ1 reporting: content-type breakdown and failure-review queue |
| Yi Su ([@YiSu-Camryn](https://github.com/YiSu-Camryn)) | RQ3 zoom-in reranking: development grid, selection rule, controls, held-out evaluation |

How we worked together: [CONTRIBUTING.md](CONTRIBUTING.md). Decisions and why: [docs/DECISIONS.md](docs/DECISIONS.md).

## Citation

If you use this code or these results, please cite the repository ([CITATION.cff](CITATION.cff)) and
the benchmark:

```bibtex
@misc{lyu2026vdrlocalization,
  title  = {Do Visual Document Retrievers Know Where the Answer Is?},
  author = {Lyu, Linfeng and Makarovsky, David and Elangovan, Parthav and Huang, Junyun and Su, Yi},
  year   = {2026},
  note   = {UMass Amherst COMPSCI 682 final project},
  url    = {https://github.com/EigenTrace/cs682-vdr-localization}
}

@inproceedings{loison2026vidorev3,
  title     = {{ViDoRe V3}: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios},
  author    = {Loison, Antonio and Mac{\'e}, Quentin and Edy, Antoine and Xing, Victor and Balough, Tom and Moreira, Gabriel de Souza P. and Liu, Bo and Faysse, Manuel and Hudelot, C{\'e}line and Viaud, Gautier},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics},
  year      = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). ViDoRe V3 itself is not included; it is
distributed by its authors under its own terms on Hugging Face.

## Acknowledgments

We thank the ViDoRe V3 authors for the benchmark and its evidence annotations, and the
[colpali-engine](https://github.com/illuin-tech/colpali) maintainers for the retriever
implementations we build on. Key methods: ColPali (Faysse et al., ICLR 2025), ColBERT (Khattab &
Zaharia, SIGIR 2020), reciprocal rank fusion (Cormack et al., SIGIR 2009) and the pointing game
(Zhang et al., ECCV 2016).
