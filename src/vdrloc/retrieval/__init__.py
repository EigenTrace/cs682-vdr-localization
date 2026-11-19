"""Retrievers. BM25 / dense text / fusion: Member B. Late interaction + cache: Member C."""

from vdrloc.retrieval.base import Retriever, Run, read_trec, write_trec
from vdrloc.retrieval.fusion import reciprocal_rank_fusion
from vdrloc.retrieval.late_interaction import (
    LateInteractionRetriever,
    MultiVectorEncoder,
    PageEmbedding,
    maxsim,
    maxsim_matrix,
)

__all__ = [
    "LateInteractionRetriever",
    "MultiVectorEncoder",
    "PageEmbedding",
    "Retriever",
    "Run",
    "maxsim",
    "maxsim_matrix",
    "read_trec",
    "reciprocal_rank_fusion",
    "write_trec",
]
