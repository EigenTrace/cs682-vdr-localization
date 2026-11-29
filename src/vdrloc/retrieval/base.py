"""Shared retrieval types and run-file I/O.

A *run* is ``{query_id: {corpus_id: score}}`` with string ids, higher score = more relevant. We save
runs in TREC format (``qid Q0 docid rank score tag``) so they can be checked with standard tools.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import Query

Run = dict[str, dict[str, float]]


@runtime_checkable
class Retriever(Protocol):
    """Every retriever implements this. See docs/EXPERIMENTS.md to add a new one."""

    name: str

    def index(self, corpus: CorpusData) -> None:
        """Prepare the corpus (build an index or encode pages). May be slow; should cache."""

    def search(self, queries: Sequence[Query], k: int = 100) -> Run:
        """Return the top-``k`` pages for each query."""


def topk_from_scores(
    scores: torch.Tensor, query_ids: Sequence[int | str], doc_ids: Sequence[int | str], k: int
) -> Run:
    """Turn a ``(n_queries, n_docs)`` score matrix into a run."""
    if scores.shape != (len(query_ids), len(doc_ids)):
        raise ValueError(
            f"scores shape {tuple(scores.shape)} != ({len(query_ids)}, {len(doc_ids)})"
        )
    if not bool(torch.isfinite(scores).all()):  # topk would rank NaN above every real score
        bad = (~torch.isfinite(scores)).any(dim=0).nonzero().flatten().tolist()
        raise ValueError(
            f"scores contain NaN or inf for {len(bad)} document(s), e.g. "
            f"{[doc_ids[j] for j in bad[:5]]}; check the embeddings (fp16 overflow?)"
        )
    k = min(k, len(doc_ids))
    values, idx = torch.topk(scores.float(), k=k, dim=1)
    run: Run = {}
    for row, qid in enumerate(query_ids):
        run[str(qid)] = {
            str(doc_ids[j]): float(v) for v, j in zip(values[row].tolist(), idx[row].tolist())
        }
    return run


def ranked(run_for_query: dict[str, float]) -> list[str]:
    """Doc ids sorted by score (desc), ties broken by id for determinism."""
    return [d for d, _ in sorted(run_for_query.items(), key=lambda kv: (-kv[1], kv[0]))]


def write_trec(run: Run, path: str | Path, tag: str = "vdrloc") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid in sorted(run, key=_num_key):
            for rank, doc in enumerate(ranked(run[qid]), start=1):
                f.write(f"{qid} Q0 {doc} {rank} {run[qid][doc]:.6f} {tag}\n")


def read_trec(path: str | Path) -> Run:
    run: Run = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc, _, score = parts[:5]
            run.setdefault(qid, {})[doc] = float(score)
    return run


def _num_key(s: str):
    return (0, int(s)) if s.isdigit() else (1, s)
