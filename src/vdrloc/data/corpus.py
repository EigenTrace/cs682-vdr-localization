"""In-memory view of one corpus: pages, queries, relevance labels and lazy page images."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from PIL import Image

from vdrloc.data.schema import Page, Qrel, Query


@dataclass
class CorpusData:
    """Everything an experiment needs from one corpus.

    Retrieval is always *within* a corpus (as in ViDoRe V3): queries of ``computer_science`` only
    search ``computer_science`` pages. Ids are the dataset's integer ids; runs and metrics use their
    string form.
    """

    name: str
    pages: dict[int, Page]
    queries: dict[int, Query]
    qrels: dict[int, list[Qrel]]  # query_id -> relevant pages (score > 0)
    image_loader: Callable[[int], Image.Image] | None = field(default=None, repr=False)

    # ---- images -------------------------------------------------------------------------------
    def image(self, corpus_id: int) -> Image.Image:
        if self.image_loader is None:
            raise RuntimeError(f"{self.name} was loaded without images (with_images=False)")
        return self.image_loader(corpus_id).convert("RGB")

    # ---- labels -------------------------------------------------------------------------------
    def relevance(self) -> dict[str, dict[str, int]]:
        """``{query_id: {corpus_id: score}}`` with string ids, the format the metrics expect."""
        return {
            str(qid): {str(q.corpus_id): q.score for q in qrels if q.score > 0}
            for qid, qrels in self.qrels.items()
        }

    def qrel(self, query_id: int, corpus_id: int) -> Qrel | None:
        for q in self.qrels.get(query_id, []):
            if q.corpus_id == corpus_id:
                return q
        return None

    def query_list(self) -> list[Query]:
        return [self.queries[qid] for qid in sorted(self.queries)]

    # ---- reporting ----------------------------------------------------------------------------
    def summary(self) -> dict:
        all_qrels = [q for qs in self.qrels.values() for q in qs]
        content = Counter(c for q in all_qrels for c in q.content_types)
        qtypes = Counter(t for q in self.queries.values() for t in q.query_types)
        return {
            "corpus": self.name,
            "pages": len(self.pages),
            "queries": len(self.queries),
            "qrels": len(all_qrels),
            "qrels_with_boxes": sum(1 for q in all_qrels if q.boxes),
            "boxes": sum(len(q.boxes) for q in all_qrels),
            "relevant_pages_per_query": round(len(all_qrels) / max(1, len(self.queries)), 2),
            "content_types": dict(content.most_common()),
            "query_types": dict(qtypes.most_common()),
        }
