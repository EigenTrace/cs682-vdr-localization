"""Zoom-in reranking (RQ3). Owner: Member E.

For each query, take the base retriever's top-k pages. For each page, find the region the retriever
attended to, crop it, re-encode the crop (which the model then sees at higher effective resolution),
and re-score::

    new_score = base_score + weight * MaxSim(query, crop)

Pages below the top-k keep their order underneath the reranked ones.

Crop strategies (``crop_strategy``):

``peak_window`` (default)  a window covering ``fraction`` of the page area, centred on the peak of
                           the smoothed heatmap. Robust to sparse argmax heatmaps.
``top_cells``              bounding box of the top ``fraction`` of cells. Often the whole page when
                           hot cells are scattered; kept for comparison.

Controls (``mode``) that separate *where* we zoom from simply *more pixels*:

``attribution``  crop around the heatmap peak region (the method)
``random``       a crop of the same size at a random position
``full``         the whole page, re-encoded by ``crop_encoder`` (e.g. ColQwen2.5 with a higher
                 ``max_num_visual_tokens``). With the same encoder this reproduces the base ranking,
                 which is a useful sanity check.

Tune ``weight``, ``fraction`` and ``k`` on the dev corpus (computer_science) only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
from PIL import Image

from vdrloc.localization.attribution import patch_attribution
from vdrloc.localization.geometry import Box, cells_to_box, peak_window, top_fraction_cells
from vdrloc.retrieval.base import Run, ranked
from vdrloc.retrieval.late_interaction import MultiVectorEncoder, PageEmbedding, maxsim
from vdrloc.utils import batched

MODES = ("attribution", "random", "full")


@dataclass
class ZoomConfig:
    k: int = 10
    fraction: float = 0.1
    pad: float = 0.05
    min_side: float = 0.25  # crops are at least this fraction of the page width and height
    weight: float = 0.5
    mode: str = "attribution"
    method: str = "argmax"
    crop_strategy: str = "peak_window"
    seed: int = 0
    encode_batch: int = 4

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.crop_strategy not in ("peak_window", "top_cells"):
            raise ValueError("crop_strategy must be peak_window or top_cells")


def expand_to_min(box: Box, width: int, height: int, min_side: float) -> Box:
    """Grow a box around its centre so each side is at least ``min_side`` x the page side."""
    x1, y1, x2, y2 = box
    need_w, need_h = min_side * width, min_side * height
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, need_w), max(y2 - y1, need_h)
    x1, x2 = cx - w / 2, cx + w / 2
    y1, y2 = cy - h / 2, cy + h / 2
    # shift back inside the page
    dx = -x1 if x1 < 0 else (width - x2 if x2 > width else 0.0)
    dy = -y1 if y1 < 0 else (height - y2 if y2 > height else 0.0)
    return (
        max(0.0, x1 + dx),
        max(0.0, y1 + dy),
        min(float(width), x2 + dx),
        min(float(height), y2 + dy),
    )


def random_box_like(box: Box, width: int, height: int, rng: np.random.Generator) -> Box:
    w, h = box[2] - box[0], box[3] - box[1]
    x1 = rng.uniform(0, max(0.0, width - w))
    y1 = rng.uniform(0, max(0.0, height - h))
    return (x1, y1, x1 + w, y1 + h)


def crop_image(image: Image.Image, box: Box) -> Image.Image:
    """Crop to ``box`` (page pixels). Synthetic word boxes in ``image.info`` are carried over."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    out = image.crop((x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)))
    if "words" in image.info:
        words = []
        for text, (wx1, wy1, wx2, wy2) in image.info["words"]:
            nx1, ny1 = max(wx1, x1) - x1, max(wy1, y1) - y1
            nx2, ny2 = min(wx2, x2) - x1, min(wy2, y2) - y1
            if nx2 > nx1 and ny2 > ny1:
                words.append((text, (nx1, ny1, nx2, ny2)))
        out.info["words"] = words
    return out


def box_area_fraction(box: Box, size: tuple[int, int]) -> float:
    """Share of the page a crop covers. Near 1 means the "zoom" re-encodes the whole page, which
    ``top_cells`` does when the hot cells are spread out (common with ColQwen2.5)."""
    x1, y1, x2, y2 = box
    width, height = size
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / float(width * height)


def combine_scores(
    base_scores: dict[str, float], crop_scores: dict[str, float], weight: float, k: int
) -> dict[str, float]:
    """Rerank one query: ``base + weight * crop`` for the top ``k`` base pages, the rest below.

    ``crop_scores`` must cover the top ``k`` pages; extra entries are ignored. Because the top-k
    crops of a smaller k are a prefix of a larger k's, one run at k=10 gives every k <= 10 and
    every weight offline (see :mod:`vdrloc.rerank.analysis`).
    """
    order = ranked(base_scores)
    top, rest = order[:k], order[k:]
    out = {d: base_scores[d] + weight * crop_scores[d] for d in top}
    floor = min(out.values()) if out else 0.0
    for i, d in enumerate(rest):
        out[d] = floor - 1.0 - i * 1e-6
    return out


class ZoomReranker:
    def __init__(
        self,
        encoder: MultiVectorEncoder,
        page_embedding: Callable[[int], PageEmbedding],
        image_loader: Callable[[int], Image.Image],
        config: ZoomConfig,
        crop_encoder: MultiVectorEncoder | None = None,
    ):
        self.encoder = encoder
        self.crop_encoder = crop_encoder or encoder
        self.page_embedding = page_embedding
        self.image_loader = image_loader
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)

    def crop_box(self, query_emb: torch.Tensor, corpus_id: int) -> Box:
        page = self.page_embedding(corpus_id)
        width, height = page.image_size
        if self.cfg.mode == "full":
            return (0.0, 0.0, float(width), float(height))
        heat = patch_attribution(query_emb, page, self.cfg.method).heatmap
        if self.cfg.crop_strategy == "peak_window":
            x1, y1, x2, y2 = peak_window(heat, width, height, self.cfg.fraction)
            px, py = self.cfg.pad * width, self.cfg.pad * height
            box = (
                max(0.0, x1 - px),
                max(0.0, y1 - py),
                min(float(width), x2 + px),
                min(float(height), y2 + py),
            )
        else:
            box = cells_to_box(
                top_fraction_cells(heat, self.cfg.fraction), width, height, pad=self.cfg.pad
            )
        box = expand_to_min(box, width, height, self.cfg.min_side)
        if self.cfg.mode == "random":
            box = random_box_like(box, width, height, self.rng)
        return box

    def rerank(self, base_run: Run, query_embs: dict[int, torch.Tensor]) -> tuple[Run, list[dict]]:
        new_run: Run = {}
        details: list[dict] = []
        for qid_str, scores in base_run.items():
            qid = int(qid_str)
            q = query_embs[qid]
            top = ranked(scores)[: self.cfg.k]
            boxes = {d: self.crop_box(q, int(d)) for d in top}
            crop_scores: dict[str, float] = {}
            for chunk in batched(top, self.cfg.encode_batch):
                crops = [crop_image(self.image_loader(int(d)), boxes[d]) for d in chunk]
                for d, emb in zip(chunk, self.crop_encoder.encode_images(crops)):
                    crop_scores[d] = maxsim(q, emb.embeddings)
            new_run[qid_str] = combine_scores(scores, crop_scores, self.cfg.weight, self.cfg.k)
            combined = new_run[qid_str]
            for d in top:
                details.append(
                    {
                        "query_id": qid,
                        "corpus_id": int(d),
                        "base": scores[d],
                        "crop": crop_scores[d],
                        "combined": combined[d],
                        "box": [round(v, 1) for v in boxes[d]],
                        "area": round(box_area_fraction(boxes[d], self.page_size(int(d))), 4),
                    }
                )
        return new_run, details

    def page_size(self, corpus_id: int) -> tuple[int, int]:
        return self.page_embedding(corpus_id).image_size

    def config_dict(self) -> dict:
        return asdict(self.cfg)
