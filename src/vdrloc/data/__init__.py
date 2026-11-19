"""Data loading. Owner: Member A (see docs/TASKS.md)."""

from vdrloc.data.corpora import CORPORA, SUBSETS, CorpusInfo, resolve_corpora
from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import EvidenceBox, Page, Qrel, Query

__all__ = [
    "CORPORA",
    "SUBSETS",
    "CorpusData",
    "CorpusInfo",
    "EvidenceBox",
    "Page",
    "Qrel",
    "Query",
    "load_corpus",
    "resolve_corpora",
]


def load_corpus(*args, **kwargs) -> CorpusData:
    """Lazy wrapper so ``import vdrloc.data`` does not import the ``datasets`` library."""
    from vdrloc.data.vidore import load_corpus as _load

    return _load(*args, **kwargs)
