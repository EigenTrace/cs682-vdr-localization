"""Load ViDoRe V3 corpora from the Hugging Face Hub.

Each dataset repo has configs ``corpus`` (page image + extracted markdown), ``queries``, ``qrels``
and ``documents_metadata``, each with a single ``test`` split. The first call downloads the parquet
files into the Hugging Face cache (``$HF_HOME``, or ``$VDRLOC_HF_CACHE``); later calls are offline.

Sizes to expect: roughly 0.4-1.3 GB per corpus, mostly page images (about 1700x2200 px JPEGs).
"""

from __future__ import annotations

from collections import defaultdict

from vdrloc.data.corpora import CORPORA
from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import EvidenceBox, Page, Qrel, Query
from vdrloc.paths import hf_cache_dir
from vdrloc.utils import get_logger

log = get_logger(__name__)
SPLIT = "test"


def load_corpus(
    name: str,
    language: str = "english",
    with_images: bool = True,
    max_queries: int | None = None,
) -> CorpusData:
    """Load one ViDoRe V3 corpus.

    Args:
        name: a key of :data:`vdrloc.data.corpora.CORPORA`, e.g. ``"computer_science"``.
        language: query language to keep (the six languages are separate rows).
        with_images: if False, page images are not decoded (enough for text retrieval and stats).
        max_queries: keep only the first N queries (by id) for quick debugging runs.
    """
    from datasets import load_dataset  # imported lazily: slow import

    if name == "synthetic":
        from vdrloc.data.synthetic import make_synthetic_corpus

        return make_synthetic_corpus()
    info = CORPORA[name]
    cache = str(hf_cache_dir()) if hf_cache_dir() else None
    log.info("Loading %s (%s) from the Hugging Face Hub", name, info.hf_repo)

    corpus_ds = load_dataset(info.hf_repo, "corpus", split=SPLIT, cache_dir=cache)
    queries_ds = load_dataset(info.hf_repo, "queries", split=SPLIT, cache_dir=cache)
    qrels_ds = load_dataset(info.hf_repo, "qrels", split=SPLIT, cache_dir=cache)

    # Pages: read text columns only, so images are not decoded here.
    text_cols = corpus_ds.select_columns(["corpus_id", "doc_id", "page_number_in_doc", "markdown"])
    pages: dict[int, Page] = {}
    row_of: dict[int, int] = {}
    for row_idx, row in enumerate(text_cols):
        cid = int(row["corpus_id"])
        pages[cid] = Page(
            name, cid, row["doc_id"], int(row["page_number_in_doc"]), row["markdown"] or ""
        )
        row_of[cid] = row_idx

    queries: dict[int, Query] = {}
    for row in queries_ds:
        if row["language"] != language:
            continue
        qid = int(row["query_id"])
        queries[qid] = Query(
            corpus=name,
            query_id=qid,
            text=row["query"],
            language=row["language"],
            query_types=tuple(row.get("query_types") or ()),
            query_format=row.get("query_format") or "",
            content_types=tuple(row.get("content_type") or ()),
            answer=row.get("answer") or "",
        )
    if max_queries is not None:
        keep = sorted(queries)[:max_queries]
        queries = {qid: queries[qid] for qid in keep}

    qrels: dict[int, list[Qrel]] = defaultdict(list)
    for row in qrels_ds:
        qid = int(row["query_id"])
        if qid not in queries or int(row["score"]) <= 0:
            continue
        boxes = tuple(
            EvidenceBox(int(b["annotator"]), int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"]))
            for b in (row.get("bounding_boxes") or [])
        )
        qrels[qid].append(
            Qrel(
                qid,
                int(row["corpus_id"]),
                int(row["score"]),
                tuple(row.get("content_type") or ()),
                boxes,
            )
        )

    missing = [qid for qid in queries if qid not in qrels]
    if missing:
        log.warning("%s: %d queries have no relevant page and will score 0", name, len(missing))

    image_loader = None
    if with_images:
        image_col = corpus_ds.select_columns(["image"])

        def image_loader(corpus_id: int):
            return image_col[row_of[corpus_id]]["image"]

    data = CorpusData(name, pages, queries, dict(qrels), image_loader)
    log.info("%s: %d pages, %d %s queries", name, len(pages), len(queries), language)
    return data


def load_corpora(names: list[str], **kwargs) -> dict[str, CorpusData]:
    return {name: load_corpus(name, **kwargs) for name in names}
