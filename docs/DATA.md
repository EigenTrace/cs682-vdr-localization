# Data: ViDoRe V3

We use the eight public corpora of [ViDoRe V3](https://arxiv.org/abs/2601.08620) (Loison et al.,
ACL 2026), hosted on the Hugging Face Hub under `vidore/vidore_v3_<corpus>`. Nothing is stored in
this repository: the loader downloads on first use and caches locally.

## Getting the data

```bash
vdrloc stats --corpora core        # downloads text + labels (and images, see below), prints statistics
vdrloc download --corpora core     # same, and decodes one page image to prove images work
```

From Python:

```python
from vdrloc.data import load_corpus

cs = load_corpus("computer_science")  # pages, English queries, relevance, boxes
cs.summary()  # counts by content type / query type
img = cs.image(157)  # PIL page image (decoded lazily)
cs.qrels[0][0].boxes  # human evidence boxes for query 0's first relevant page
```

- **Where it goes:** the Hugging Face cache (`~/.cache/huggingface`, or `$HF_HOME`). Set
  `VDRLOC_HF_CACHE` to use a different folder for datasets only.
- **Size (parquet download):** computer_science 0.5 GB, hr 0.4 GB, pharmaceuticals 0.7 GB,
  finance_en 1.2 GB, so about 2.8 GB for the core subset; almost all of it is page images (JPEG,
  about 1700×2200 px for portrait pages; slides are landscape).
- **Rate limits:** anonymous downloads work. If you hit limits, create a free Hugging Face token
  and `export HF_TOKEN=...` (on Colab: add `HF_TOKEN` in Secrets).
- **Licence:** the Computer Science corpus is CC-BY-4.0; Member A checks the others and records them below.

## Corpora

| Corpus | Documents in | Pages | Queries (English) | ColQwen2.5 nDCG@10 in V3 Table 1 | Subset |
|---|---|---|---|---|---|
| computer_science | English | 1,360 | 215 | 72.3 | `dev`, `core` |
| hr | English | 1,110 | 318 | 51.2 | `core`, `core_test` |
| pharmaceuticals | English | 2,313 | 364 | 57.9 | `core`, `core_test` |
| finance_en | English | 2,942 | 309 | (ambiguous in table) | `core`, `core_test` |
| industrial | English | 5,244 | 283 | 41.3 | `extension` |
| physics | **French** | 1,674 | 302 | 45.9 | `extension` |
| energy | **French** | 2,225 | 308 | 59.7 | `extension` |
| finance_fr | **French** | 2,384 | 320 | (ambiguous in table) | `extension` |

Subsets are defined in `src/vdrloc/data/corpora.py`:

- `dev` = computer_science: the **only** corpus used for tuning anything (zoom-in weight, crop size, …).
- `core` = the four English-document corpora (~7.7K pages, ~1.2K queries): the main results.
- `core_test` = core minus `dev`: where tuned methods are reported.
- `extension`, `all`: if time allows. Physics and Energy are French documents, so their English
  queries are translations (a cross-lingual setting; report separately).

## What the loader gives you

| Record | Fields | Notes |
|---|---|---|
| `Page` | `corpus_id`, `doc_id`, `page_number`, `markdown` | `markdown` is the page text extracted by the V3 authors; it can be empty (pure images) |
| `Query` | `query_id`, `text`, `query_types`, `query_format`, `content_types`, `answer` | English only by default (`language=` to change) |
| `Qrel` | `query_id`, `corpus_id`, `score`, `content_types`, `boxes` | only relevant pages (score > 0) are kept |
| `EvidenceBox` | `annotator`, `x1`, `y1`, `x2`, `y2` | pixels of the **original** page image |

Values you will see:

- `score` (ViDoRe V3 paper, Table 23): 2 = fully relevant, "the page contains the complete
  answer"; 1 = critically relevant, "facts or information required to answer the query, though
  additional information is required"; 0 = not relevant (every page not listed). nDCG uses these
  grades as gains.
- `query_types` (multi-label): extractive, open-ended, compare-contrast, enumerative, multi-hop, boolean, numerical.
- `query_format`: question, instruction, keyword.
- `content_types` (multi-label, per relevant page): Text, Table, Infographic, Chart, Image, Other,
  `Mixed` (Physics and Energy only), and rarely `N/A (If relevance score=0)`.

Full counts per corpus: [`results/summary/data_stats.md`](../results/summary/data_stats.md). What the
evidence boxes look like (size, annotators, odd boxes): [`results/summary/box_audit.csv`](../results/summary/box_audit.csv)
and the 2026-11-30 entry in [DECISIONS.md](DECISIONS.md).

Example (computer_science, query 0, *"Is a variable name starting with a digit allowed in Python…?"*):
relevant page 157 with score 2, content type Text, one box from annotator 0 at
x 182–1506, y 666–821 on a 1700×2200 page.

## Caveats (read before analysing)

1. **Six languages are separate rows.** Each query appears in English, French, Spanish, Italian,
   German and Portuguese with *different* `query_id`s, and qrels are duplicated per language.
   Always filter by language (the loader does); never pool languages by accident.
2. **Retrieval is per corpus.** A query only searches its own corpus, as in V3.
3. **Boxes per page.** Most relevant pages have boxes from one annotator, some from two. Zone
   metrics take the best-matching annotator (as V3 does); pointing accepts a hit in any box.
4. **V3 reference numbers.** Table 1 may average over query languages; our English-only numbers
   can differ by a few points. The finance columns are ambiguous (two "Fin." columns).
5. **Box coordinates** are checked against page size at load time of each localization run; the
   pipeline logs a warning if boxes extend past the page. The audit found none past the page in
   `core`, and six zero-area boxes (stray clicks) that are harmless.
6. **Evidence size differs a lot by corpus.** The median relevant page has 11–18% of its area
   inside the evidence in C.S., HR and Finance, but 59% in Pharmaceuticals (mostly slides boxed as a
   whole). Compare Dice per corpus.

## Training data (stretch goal only)

`vidore/colpali_train_set`: 118,195 train / 500 test query–page pairs (columns `query`, `image`).
The LoRA starter streams only the examples it needs. It shares no pages with V3.
