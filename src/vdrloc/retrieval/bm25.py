"""BM25 over the extracted page markdown: the simple baseline. Owner: Member B."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import Query
from vdrloc.retrieval.base import Run


class BM25Retriever:
    """BM25 (Robertson & Zaragoza 2009) via the ``bm25s`` library.

    Pages with empty markdown (e.g. pure images) get no score. Queries whose words never occur in
    the corpus return an empty ranking, which the metrics count as 0.
    """

    def __init__(
        self, name: str = "bm25", k1: float = 1.5, b: float = 0.75, stopwords: str | None = "en"
    ):
        self.name = name
        self.k1, self.b, self.stopwords = k1, b, stopwords
        self.doc_ids: list[int] = []
        self._model = None

    def index(self, corpus: CorpusData) -> None:
        import bm25s

        self.doc_ids = sorted(corpus.pages)
        texts = [corpus.pages[i].markdown or "" for i in self.doc_ids]
        tokens = bm25s.tokenize(texts, stopwords=self.stopwords, show_progress=False)
        self._model = bm25s.BM25(k1=self.k1, b=self.b)
        self._model.index(tokens, show_progress=False)

    def score_matrix(self, texts: Sequence[str]) -> np.ndarray:
        """``(n_queries, n_docs)`` BM25 scores, in ``self.doc_ids`` order."""
        import bm25s

        if self._model is None:
            raise RuntimeError("call index() first")
        out = np.zeros((len(texts), len(self.doc_ids)), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = bm25s.tokenize(
                [text], stopwords=self.stopwords, show_progress=False, return_ids=False
            )[0]
            known = [t for t in tokens if t in self._model.vocab_dict]
            if known:
                out[row] = self._model.get_scores(known)
        return out

    def search(self, queries: Sequence[Query], k: int = 100) -> Run:
        scores = self.score_matrix([q.text for q in queries])
        run: Run = {}
        k = min(k, len(self.doc_ids))
        for row, q in enumerate(queries):
            s = scores[row]
            top = np.argsort(-s, kind="stable")[:k]
            run[str(q.query_id)] = {str(self.doc_ids[j]): float(s[j]) for j in top if s[j] > 0}
        return run
