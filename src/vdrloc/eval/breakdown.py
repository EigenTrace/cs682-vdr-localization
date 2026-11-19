"""Per-group results: by content type and by query type (RQ2). Owner: Member A, used by Member B.

Queries can carry several labels (e.g. content types ["Table", "Text"]), so a query is counted in
every group it belongs to; group sizes therefore add up to more than the number of queries.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from vdrloc.data.corpus import CorpusData


def query_groups(corpus: CorpusData, field: str) -> dict[str, list[str]]:
    """``{query_id: [labels]}`` for ``field`` in {"content_types", "query_types", "query_format"}."""
    out: dict[str, list[str]] = {}
    for qid, q in corpus.queries.items():
        value = getattr(q, field)
        out[str(qid)] = [value] if isinstance(value, str) else list(value) or ["(none)"]
    return out


def breakdown(
    per_query: Mapping[str, Mapping[str, float]],
    groups: Mapping[str, Sequence[str]],
    metric: str,
    min_size: int = 1,
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for qid, values in per_query.items():
        for label in groups.get(qid, ["(none)"]):
            buckets[label].append(values[metric])
    rows = {
        label: {"n": len(vals), "mean": float(np.mean(vals))}
        for label, vals in buckets.items()
        if len(vals) >= min_size
    }
    return dict(sorted(rows.items(), key=lambda kv: -kv[1]["n"]))
