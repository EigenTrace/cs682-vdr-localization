"""Turn MaxSim scores into a heatmap over the page (RQ1). Owner: Member D.

For query tokens ``q_i`` and page tokens ``d_j`` the MaxSim score is ``sum_i max_j q_i . d_j``.
Each query token "wins" exactly one page token, so the score can be split exactly across page
tokens. Methods:

``argmax`` (default)
    Credit each page token with the similarities of the query tokens it wins. The heatmap sums to the
    share of the score that came from image patches; ``spatial_share`` reports that share (the rest
    went to prompt or global-view tokens, which have no position). Cells that win nothing get a tiny
    tie-break from the ``max`` map so that "top 10% of cells" is well defined.
``max``
    For each cell, its best similarity to any query token (the usual ColPali "similarity map").
``mean``
    For each cell, its mean similarity over query tokens.
``argmax_smooth``
    ``argmax`` followed by a 3x3 binomial blur, so neighbouring hot cells form regions. Usually better
    for Dice (zones are contiguous), while plain ``argmax`` is the faithful decomposition.
``argmax_words`` / ``argmax_pads``
    ``argmax`` using only some query tokens. colpali-engine appends ``n_aug`` (10) query-augmentation
    tokens to every query (``<|endoftext|>`` for ColQwen2.5); with left-to-right attention they are
    the only tokens that have seen the whole question. ``argmax_pads`` credits only those, and
    ``argmax_words`` only the question's own tokens. ``score`` and ``spatial_share`` then refer to
    that subset.

Note: the peak of the ``max`` map is the cell of the single strongest query-token/cell match, so
pointing with ``max`` is "point at the strongest single match".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from vdrloc.localization.geometry import smooth
from vdrloc.retrieval.late_interaction import PageEmbedding

METHODS = ("argmax", "max", "mean", "argmax_smooth", "argmax_words", "argmax_pads")
N_AUG = 10  # query-augmentation tokens colpali-engine appends to every query
_TIEBREAK = 1e-4


@dataclass
class Attribution:
    heatmap: torch.Tensor  # (ny, nx) float32, higher = more responsible for the match
    score: float  # the page's MaxSim score for this query
    spatial_share: float  # fraction of the score credited to image-patch tokens (nan if score <= 0)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if float(hi - lo) > 0 else torch.zeros_like(x)


def patch_attribution(
    query: torch.Tensor, page: PageEmbedding, method: str = "argmax", n_aug: int = N_AUG
) -> Attribution:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    q = query.float()
    if method in ("argmax_words", "argmax_pads"):
        if not 0 < n_aug < q.shape[0]:
            raise ValueError(f"query has {q.shape[0]} tokens; cannot split off {n_aug} pads")
        q = q[-n_aug:] if method == "argmax_pads" else q[:-n_aug]
    p = page.embeddings.float()
    sims = q @ p.T  # (Lq, Lp)
    best_val, best_idx = sims.max(dim=1)
    score = float(best_val.sum())
    credit = torch.zeros(p.shape[0]).index_add_(0, best_idx, best_val)
    grid = page.grid_index
    spatial = float(credit[grid].sum())
    share = spatial / score if score > 0 else math.nan

    max_map = sims[:, grid].max(dim=0).values  # (ny, nx)
    if method in ("argmax", "argmax_smooth", "argmax_words", "argmax_pads"):
        heat = credit[grid] + _TIEBREAK * _normalize(max_map)
        if method == "argmax_smooth":
            heat = smooth(heat, 3)
    elif method == "max":
        heat = max_map
    else:
        heat = sims[:, grid].mean(dim=0)
    return Attribution(heat.float(), score, share)
