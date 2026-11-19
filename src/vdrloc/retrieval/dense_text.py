"""Dense single-vector retrieval over page markdown (BGE-M3 by default). Owner: Member B."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import Query
from vdrloc.retrieval.base import Run, topk_from_scores

TextEncoder = Callable[[Sequence[str]], np.ndarray]  # texts -> (n, d) L2-normalized


def sentence_transformer_encoder(
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 16,
    max_length: int = 1024,
    device: str | None = None,
) -> TextEncoder:
    """Wrap a sentence-transformers model. BGE-M3 dense vectors use CLS pooling + L2 norm."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_length

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )

    return encode


class DenseTextRetriever:
    def __init__(self, name: str = "bge_m3", encoder: TextEncoder | None = None, **encoder_kwargs):
        self.name = name
        self._encoder = encoder
        self._encoder_kwargs = encoder_kwargs
        self.doc_ids: list[int] = []
        self.doc_vecs: np.ndarray | None = None

    @property
    def encoder(self) -> TextEncoder:
        if self._encoder is None:
            self._encoder = sentence_transformer_encoder(**self._encoder_kwargs)
        return self._encoder

    def index(self, corpus: CorpusData) -> None:
        self.doc_ids = sorted(corpus.pages)
        # Empty pages get a placeholder so every page has a vector (they will simply score low).
        texts = [corpus.pages[i].markdown.strip() or "[empty page]" for i in self.doc_ids]
        self.doc_vecs = np.asarray(self.encoder(texts), dtype=np.float32)

    def search(self, queries: Sequence[Query], k: int = 100) -> Run:
        if self.doc_vecs is None:
            raise RuntimeError("call index() first")
        q = np.asarray(self.encoder([x.text for x in queries]), dtype=np.float32)
        scores = torch.from_numpy(q @ self.doc_vecs.T)
        return topk_from_scores(scores, [x.query_id for x in queries], self.doc_ids, k)
