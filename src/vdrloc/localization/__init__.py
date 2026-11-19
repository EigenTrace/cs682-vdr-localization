"""Evidence localization (RQ1). Owner: Member D."""

from vdrloc.localization.attribution import METHODS, Attribution, patch_attribution
from vdrloc.localization.geometry import cells_to_box, top_fraction_cells
from vdrloc.localization.metrics import (
    DEFAULT_FRACTIONS,
    localize_pair,
    pointing_hit,
    summarize,
    zone_scores,
)

__all__ = [
    "DEFAULT_FRACTIONS",
    "METHODS",
    "Attribution",
    "cells_to_box",
    "localize_pair",
    "patch_attribution",
    "pointing_hit",
    "summarize",
    "top_fraction_cells",
    "zone_scores",
]
