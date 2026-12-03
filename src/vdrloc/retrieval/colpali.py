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

import copy
import inspect
import math
import re
from collections.abc import Sequence

import torch
from PIL import Image
from torch import nn

from vdrloc.retrieval.late_interaction import PageEmbedding
from vdrloc.retrieval.offload import StagedModules, keep_embedding_on_cpu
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


def drop_unused_output_head(model: nn.Module) -> None:
    """Replace ColPali's text-generation head, whose output is never used, with a pass-through.

    ColPali runs PaliGemma's generation model but reads only its hidden states. With transformers
    5.x the head is not tied to the embedding table on load and stays on the ``meta`` device (no
    data), so ``.to("cuda")`` fails. Dropping it cannot change the embeddings and saves computing
    logits. Any other weight without data means the checkpoint did not load, which is an error.
    """
    model.model.lm_head = nn.Identity()
    empty = [name for name, p in model.named_parameters() if p.is_meta]
    if empty:
        raise RuntimeError(f"{len(empty)} weight(s) were not loaded, e.g. {empty[:5]}")


class ColEncoder:
    """Wraps a colpali-engine model + processor behind :class:`MultiVectorEncoder`.

    Args:
        family: ``colpali`` | ``colqwen2_5`` | ``colsmol``.
        checkpoint: Hugging Face model id (defaults in :data:`DEFAULT_CHECKPOINTS`).
        device / dtype: ``auto`` picks bf16 on CUDA GPUs where PyTorch supports it (emulated on a
            T4), fp32 on CPU; see :func:`vdrloc.utils.resolve_dtype`.
        max_num_visual_tokens: ColQwen2.5 only. Default (None) keeps the checkpoint setting (768).
            Raising it encodes pages at higher resolution (used by the zoom-in "full page" control).
        low_vram: ColQwen2.5 on a CUDA GPU only, for 8 GB cards. Each call to
            :meth:`encode_images` runs the vision tower over all its pages, then the language model,
            with only one of the two on the GPU. Same weights and precision; pages go through the
            model one at a time. Use a large ``encode_batch`` (e.g. 32) so the parts are swapped
            rarely.
    """

    def __init__(
        self,
        family: str,
        checkpoint: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_num_visual_tokens: int | None = None,
        name: str | None = None,
        low_vram: bool = False,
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
        if low_vram and (family != "colqwen2_5" or self.device.type != "cuda"):
            raise ValueError("low_vram only applies to colqwen2_5 on a CUDA GPU")
        self.low_vram = low_vram
        log.info("Loading %s on %s (%s)", self.checkpoint, self.device, self.dtype)
        self.model = model_cls.from_pretrained(self.checkpoint, torch_dtype=self.dtype).eval()
        if family == "colpali":
            drop_unused_output_head(self.model)
        if low_vram:
            self._stages = self._staged_modules()
        else:
            self.model.to(self.device)
        self.processor = proc_cls.from_pretrained(self.checkpoint, **proc_kwargs)

    def with_processor(
        self, max_num_visual_tokens: int | None, name: str | None = None
    ) -> ColEncoder:
        """The same model (shared weights, no second copy in memory) with its own processor, e.g.
        pages at more visual tokens for the zoom-in "full page" control."""
        if max_num_visual_tokens is not None and self.family != "colqwen2_5":
            raise ValueError("max_num_visual_tokens only applies to colqwen2_5")
        _, proc_cls = _classes(self.family)
        kwargs = (
            {}
            if max_num_visual_tokens is None
            else {"max_num_visual_tokens": max_num_visual_tokens}
        )
        other = copy.copy(self)
        other.processor = proc_cls.from_pretrained(self.checkpoint, **kwargs)
        other.name = name or self.name
        return other

    # ---- public API ---------------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, images: Sequence[Image.Image]) -> list[PageEmbedding]:
        images = [im.convert("RGB") for im in images]
        if self.low_vram:
            return self._encode_images_staged(images)
        batch = self.processor.process_images(images)
        # PaliGemma's processor adds labels that are all -100 (ignore every token). Passing them
        # would make the model compute a training loss from the output head we dropped.
        batch.pop("labels", None)
        out = self.model(**batch.to(self.device))  # (B, L, D), L2-normalized per token
        return [self._page_embedding(batch, i, out[i], image) for i, image in enumerate(images)]

    @torch.no_grad()
    def encode_queries(self, texts: Sequence[str]) -> list[torch.Tensor]:
        if self.low_vram:
            self._stages.use("language")
        batch = self.processor.process_queries(list(texts))
        out = self.model(**batch.to(self.device))
        mask = batch["attention_mask"].bool()
        return [out[i][mask[i]].to(torch.float16).cpu() for i in range(len(texts))]

    def _page_embedding(self, batch, i: int, out: torch.Tensor, image) -> PageEmbedding:
        """Drop padding from row ``i``'s output ``(L, D)`` and locate its patch tokens."""
        valid = batch["attention_mask"][i].bool().cpu()
        grid_padded = self._grid_index(batch, i).cpu()  # positions in the padded sequence
        new_pos = torch.cumsum(valid.long(), 0) - 1  # padded position -> compact position
        if not bool(valid[grid_padded].all()):
            raise RuntimeError("an image patch token was marked as padding")
        emb = out[valid.to(out.device)].to(torch.float16).cpu()
        return PageEmbedding(emb, new_pos[grid_padded], image.size)

    # ---- low_vram: vision tower and language model take turns on the GPU ------------------------
    def _staged_modules(self) -> StagedModules:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

        if "mm_encoder_outputs" not in inspect.signature(Qwen2_5_VLModel.forward).parameters:
            raise RuntimeError(
                "low_vram needs a transformers version whose Qwen2.5-VL forward accepts "
                "mm_encoder_outputs (verified with 5.24.1)"
            )
        if self.model.mask_non_image_embeddings:
            raise RuntimeError("low_vram does not support mask_non_image_embeddings")
        keep_embedding_on_cpu(self.model.language_model.embed_tokens, self.device)
        layers = self.model.language_model
        return StagedModules(
            {
                "vision": [self.model.visual],
                "language": [
                    layers.layers,
                    layers.norm,
                    layers.rotary_emb,
                    self.model.custom_text_proj,
                ],
            },
            self.device,
        )

    def _encode_images_staged(self, images: list[Image.Image]) -> list[PageEmbedding]:
        batches = [self.processor.process_images([im]) for im in images]

        self._stages.use("vision")
        features = []
        for batch in batches:
            _, h, w = (int(v) for v in batch["image_grid_thw"][0])
            out = self.model.get_image_features(
                batch["pixel_values"][0][: h * w].to(self.device),
                batch["image_grid_thw"].to(self.device),
                return_dict=True,
            )
            out.pooler_output = tuple(x.cpu() for x in out.pooler_output)
            out.last_hidden_state = None  # not used by the language model; frees GPU memory
            features.append(out)

        self._stages.use("language")
        result = []
        for batch, image, feat in zip(batches, images, features):
            inputs = {k: v.to(self.device) for k, v in batch.items() if k != "pixel_values"}
            out = self.model(**inputs, mm_encoder_outputs={"image": feat})
            result.append(self._page_embedding(batch, 0, out[0], image))
        return result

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
