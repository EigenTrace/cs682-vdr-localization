"""Real late-interaction encoders from ``colpali-engine``: ColPali, ColQwen2.5, ColSmol. Owner: Member C.

Patch-grid extraction was checked on real ViDoRe V3 pages (1700x2200 px) with colpali-engine 0.3.18:

==============  ================================  ========================================
family          grid on a 1700x2200 page          how the grid is recovered
==============  ================================  ========================================
colpali         32 x 32 (page squashed to 448x448)  image tokens are row-major, square grid
colqwen2_5      31 rows x 24 cols (744 tokens)      ``image_grid_thw`` // spatial_merge_size
colsmol         32 x 32 (4x4 tiles of 8x8 tokens)   ``<row_r_col_c>`` tokens + processor rearrange
==============  ================================  ========================================

All three resize the whole page onto the grid (no padding), so a cell always covers an equal
fraction of the original page. ColSmol also adds a 64-token global view; those tokens count in
MaxSim but have no position, so they are left out of ``grid_index``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import torch
from PIL import Image

from vdrloc.retrieval.late_interaction import PageEmbedding
from vdrloc.utils import get_logger, resolve_device, resolve_dtype

log = get_logger(__name__)

DEFAULT_CHECKPOINTS = {
    "colpali": "vidore/colpali-v1.3",
    "colqwen2_5": "vidore/colqwen2.5-v0.2",
    "colsmol": "vidore/colSmol-256M",
}


def _classes(family: str):
    from colpali_engine.models import (
        ColIdefics3,
        ColIdefics3Processor,
        ColPali,
        ColPaliProcessor,
        ColQwen2_5,
        ColQwen2_5_Processor,
    )

    table = {
        "colpali": (ColPali, ColPaliProcessor),
        "colqwen2_5": (ColQwen2_5, ColQwen2_5_Processor),
        "colsmol": (ColIdefics3, ColIdefics3Processor),
    }
    if family not in table:
        raise ValueError(f"Unknown family {family!r}; choose one of {list(table)}")
    return table[family]


class ColEncoder:
    """Wraps a colpali-engine model + processor behind :class:`MultiVectorEncoder`.

    Args:
        family: ``colpali`` | ``colqwen2_5`` | ``colsmol``.
        checkpoint: Hugging Face model id (defaults in :data:`DEFAULT_CHECKPOINTS`).
        device / dtype: ``auto`` picks CUDA + bf16 on an L4/A100, fp16 on a T4, fp32 on CPU.
        max_num_visual_tokens: ColQwen2.5 only. Default (None) keeps the checkpoint setting (768).
            Raising it encodes pages at higher resolution (used by the zoom-in "full page" control).
    """

    def __init__(
        self,
        family: str,
        checkpoint: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_num_visual_tokens: int | None = None,
        name: str | None = None,
    ):
        self.family = family
        self.checkpoint = checkpoint or DEFAULT_CHECKPOINTS[family]
        self.name = name or family
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        model_cls, proc_cls = _classes(family)
        proc_kwargs = {}
        if max_num_visual_tokens is not None:
            if family != "colqwen2_5":
                raise ValueError("max_num_visual_tokens only applies to colqwen2_5")
            proc_kwargs["max_num_visual_tokens"] = max_num_visual_tokens
        log.info("Loading %s on %s (%s)", self.checkpoint, self.device, self.dtype)
        self.model = (
            model_cls.from_pretrained(self.checkpoint, torch_dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.processor = proc_cls.from_pretrained(self.checkpoint, **proc_kwargs)

    # ---- public API ---------------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> list[PageEmbedding]:
        images = [im.convert("RGB") for im in images]
        batch = self.processor.process_images(images)
        out = self.model(**batch.to(self.device))  # (B, L, D), L2-normalized per token
        result = []
        for i, image in enumerate(images):
            valid = batch["attention_mask"][i].bool().cpu()
            grid_padded = self._grid_index(batch, i).cpu()  # positions in the padded sequence
            new_pos = torch.cumsum(valid.long(), 0) - 1  # padded position -> compact position
            if not bool(valid[grid_padded].all()):
                raise RuntimeError("an image patch token was marked as padding")
            emb = out[i][valid.to(out.device)].to(torch.float16).cpu()
            result.append(PageEmbedding(emb, new_pos[grid_padded], image.size))
        return result

    @torch.no_grad()
    def encode_queries(self, texts: Sequence[str]) -> list[torch.Tensor]:
        batch = self.processor.process_queries(list(texts))
        out = self.model(**batch.to(self.device))
        mask = batch["attention_mask"].bool()
        return [out[i][mask[i]].to(torch.float16).cpu() for i in range(len(texts))]

    # ---- grid recovery per family ---------------------------------------------------------------
    def _grid_index(self, batch, i: int) -> torch.Tensor:
        """``(ny, nx)`` positions (in the padded sequence) of the patch token of each grid cell."""
        if self.family == "colpali":
            pos = self.processor.get_image_mask(batch)[i].cpu().nonzero().squeeze(1)
            side = math.isqrt(len(pos))
            if side * side != len(pos):
                raise RuntimeError(f"ColPali expected a square patch grid, got {len(pos)} tokens")
            return pos.view(side, side)

        if self.family == "colqwen2_5":
            pos = self.processor.get_image_mask(batch)[i].cpu().nonzero().squeeze(1)
            _, h, w = (int(v) for v in batch["image_grid_thw"][i])
            merge = int(self.model.spatial_merge_size)
            ny, nx = h // merge, w // merge
            if ny * nx != len(pos):
                raise RuntimeError(f"ColQwen2.5 grid {ny}x{nx} != {len(pos)} image tokens")
            return pos.view(ny, nx)

        if self.family == "colsmol":
            local = self.processor.get_local_image_mask(batch)[i].cpu()
            text = self.processor.tokenizer.decode(batch["input_ids"][i].tolist())
            cells = re.findall(r"<row_(\d+)_col_(\d+)>", text)
            side = math.isqrt(self.processor.image_seq_len)
            if cells:
                rows = max(int(r) for r, _ in cells)
                cols = max(int(c) for _, c in cells)
            else:  # small image: no split, a single tile
                rows = cols = 1
            nx, ny = cols * side, rows * side
            if nx * ny != int(local.sum()):
                raise RuntimeError(
                    f"ColSmol grid {ny}x{nx} != {int(local.sum())} local image tokens"
                )
            positions = torch.arange(local.shape[0], dtype=torch.float32)[:, None]
            grid = self.processor.rearrange_image_embeddings(
                positions, local, (nx, ny)
            )  # (nx, ny, 1)
            return grid.squeeze(-1).T.round().long()  # (ny, nx)

        raise ValueError(self.family)
