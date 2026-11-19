"""A deterministic stand-in for a ColPali-style model, used by tests and ``vdrloc smoke``.

It reads the word boxes stored on synthetic pages (``image.info["words"]``) and gives each grid cell
the embedding of the word covering it, so retrieval and localization behave like a perfect model.
It mimics the real models' structure: a few non-spatial prompt tokens before the patch tokens, a
``grid_index`` that is not the identity, and L2-normalized float16 vectors.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

from vdrloc.retrieval.late_interaction import PageEmbedding

N_PROMPT_TOKENS = 3


def word_vector(word: str, dim: int) -> torch.Tensor:
    seed = int.from_bytes(hashlib.md5(word.lower().encode()).digest()[:8], "little")
    vec = np.random.default_rng(seed).standard_normal(dim)
    return torch.from_numpy(vec / np.linalg.norm(vec)).float()


class FakeEncoder:
    def __init__(self, name: str = "fake", grid: tuple[int, int] = (16, 12), dim: int = 64):
        self.name = name
        self.ny, self.nx = grid
        self.dim = dim
        self.background = 0.25 * word_vector("<background>", dim)

    def encode_images(self, images: Sequence[Image.Image]) -> list[PageEmbedding]:
        return [self._encode_image(im) for im in images]

    def encode_queries(self, texts: Sequence[str]) -> list[torch.Tensor]:
        out = []
        for text in texts:
            words = re.findall(r"\w+", text.lower()) or ["<empty>"]
            vecs = [word_vector("<query>", self.dim)] + [word_vector(w, self.dim) for w in words]
            out.append(torch.stack(vecs).to(torch.float16))
        return out

    def _encode_image(self, image: Image.Image) -> PageEmbedding:
        width, height = image.size
        words = image.info.get("words", [])
        cw, ch = width / self.nx, height / self.ny
        cells = []
        for r in range(self.ny):
            for c in range(self.nx):
                # A cell "sees" the word whose box contains the cell centre.
                cx, cy = (c + 0.5) * cw, (r + 0.5) * ch
                hit = next(
                    (w for w, (x1, y1, x2, y2) in words if x1 <= cx <= x2 and y1 <= cy <= y2), None
                )
                cells.append(word_vector(hit, self.dim) if hit else self.background)
        prompt = [word_vector(f"<prompt{i}>", self.dim) for i in range(N_PROMPT_TOKENS)]
        emb = torch.stack(prompt + cells).to(torch.float16)
        grid = torch.arange(N_PROMPT_TOKENS, N_PROMPT_TOKENS + self.nx * self.ny).view(
            self.ny, self.nx
        )
        return PageEmbedding(emb, grid, (width, height))
