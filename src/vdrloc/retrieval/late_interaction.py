"""Late-interaction (ColBERT-style) retrieval over page images. Owner: Member C.

A page is a bag of token vectors ``d_j`` and a query a bag of token vectors ``q_i``. The page score
is MaxSim: for each query token take its best-matching page token, then sum over query tokens.

Every page embedding also records *where* each image-patch token sits on the page (``grid_index``),
which is what the localization code (``vdrloc.localization``) needs to turn scores into heatmaps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from PIL import Image
from tqdm.auto import tqdm

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import Query
from vdrloc.retrieval.base import Run, topk_from_scores
from vdrloc.utils import batched, get_logger, resolve_device

log = get_logger(__name__)


@dataclass
class PageEmbedding:
    """Multi-vector embedding of one page (or crop).

    Attributes:
        embeddings: ``(L, D)`` all non-padding tokens the model outputs (image patches plus prompt
            or global-view tokens). MaxSim is computed over all of them, as in the original models.
        grid_index: ``(ny, nx)`` long tensor; ``grid_index[r, c]`` is the row in ``embeddings`` of the
            patch token covering grid cell (row r, column c). Cells are equal fractions of the page:
            cell (r, c) spans x in [c*W/nx, (c+1)*W/nx) and y in [r*H/ny, (r+1)*H/ny).
        image_size: ``(width, height)`` of the image that was encoded, in pixels.
    """

    embeddings: torch.Tensor
    grid_index: torch.Tensor
    image_size: tuple[int, int]

    @property
    def grid_shape(self) -> tuple[int, int]:
        """``(ny, nx)``"""
        return tuple(self.grid_index.shape)  # type: ignore[return-value]

    def validate(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError("embeddings must be (L, D)")
        if self.grid_index.ndim != 2:
            raise ValueError("grid_index must be (ny, nx)")
        if self.grid_index.numel() and (
            int(self.grid_index.min()) < 0 or int(self.grid_index.max()) >= self.embeddings.shape[0]
        ):
            raise ValueError("grid_index points outside embeddings")


class MultiVectorEncoder(Protocol):
    """What a late-interaction model must provide. Real: :class:`ColEncoder`; tests: ``FakeEncoder``."""

    name: str

    def encode_images(self, images: Sequence[Image.Image]) -> list[PageEmbedding]: ...

    def encode_queries(self, texts: Sequence[str]) -> list[torch.Tensor]: ...


# --------------------------------------------------------------------------------------------------
# MaxSim scoring
# --------------------------------------------------------------------------------------------------
def pad_stack(tensors: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack ``(L_i, D)`` tensors into ``(N, L_max, D)`` plus a ``(N, L_max)`` validity mask."""
    n, dim = len(tensors), tensors[0].shape[1]
    length = max(t.shape[0] for t in tensors)
    out = torch.zeros(n, length, dim, dtype=tensors[0].dtype)
    mask = torch.zeros(n, length, dtype=torch.bool)
    for i, t in enumerate(tensors):
        out[i, : t.shape[0]] = t
        mask[i, : t.shape[0]] = True
    return out, mask


def maxsim(query: torch.Tensor, page: torch.Tensor) -> float:
    """MaxSim score of one query ``(Lq, D)`` against one page ``(Lp, D)``."""
    sims = query.float() @ page.float().T
    return float(sims.max(dim=1).values.sum())


def maxsim_matrix(
    queries: Sequence[torch.Tensor],
    pages: Sequence[torch.Tensor],
    device: str | torch.device = "auto",
    query_batch: int = 32,
    page_batch: int = 256,
) -> torch.Tensor:
    """``(n_queries, n_pages)`` MaxSim scores, computed in chunks to bound memory.

    Peak memory is about ``query_batch * page_batch * Lq * Lp`` floats; the defaults use ~1 GB for
    ColQwen2.5-sized pages. Lower ``page_batch`` if you run out of GPU memory.
    """
    dev = resolve_device(str(device)) if isinstance(device, str) else device
    work_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    out = torch.zeros(len(queries), len(pages), dtype=torch.float32)
    for p0 in range(0, len(pages), page_batch):
        p, pmask = pad_stack(pages[p0 : p0 + page_batch])
        p, pmask = p.to(dev, work_dtype), pmask.to(dev)
        for q0 in range(0, len(queries), query_batch):
            q, qmask = pad_stack(queries[q0 : q0 + query_batch])
            q, qmask = q.to(dev, work_dtype), qmask.to(dev)
            sims = torch.einsum("aid,bjd->abij", q, p).float()  # (Q, P, Lq, Lp)
            sims = sims.masked_fill(~pmask[None, :, None, :], float("-inf"))
            best = sims.max(dim=3).values  # (Q, P, Lq)
            best = best.masked_fill(~qmask[:, None, :], 0.0)
            out[q0 : q0 + q.shape[0], p0 : p0 + p.shape[0]] = best.sum(dim=2).cpu()
    return out


# --------------------------------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------------------------------
class LateInteractionRetriever:
    """Encodes every page once (cached on disk), then ranks pages by MaxSim.

    Args:
        encoder: a :class:`MultiVectorEncoder`.
        cache: an :class:`~vdrloc.retrieval.cache.EmbeddingCache`; strongly recommended on Colab so a
            disconnect does not lose encoded pages. ``None`` keeps everything in memory.
        encode_batch: pages per forward pass.
    """

    def __init__(
        self,
        encoder: MultiVectorEncoder,
        cache=None,
        name: str | None = None,
        encode_batch: int = 4,
        score_device: str = "auto",
        page_batch: int = 256,
    ):
        self.encoder = encoder
        self.cache = cache
        self.name = name or encoder.name
        self.encode_batch = encode_batch
        self.score_device = score_device
        self.page_batch = page_batch
        self.page_ids: list[int] = []
        self.pages: dict[int, PageEmbedding] = {}
        self._query_cache: dict[str, torch.Tensor] = {}

    # ---- indexing -----------------------------------------------------------------------------
    def index(self, corpus: CorpusData, page_ids: Sequence[int] | None = None) -> None:
        ids = sorted(page_ids if page_ids is not None else corpus.pages)
        todo = self.cache.missing(ids) if self.cache is not None else ids
        if todo:
            log.info("%s: encoding %d/%d pages of %s", self.name, len(todo), len(ids), corpus.name)
        shard = self.cache.shard_size if self.cache is not None else len(todo) or 1
        for chunk in tqdm(
            list(batched(todo, shard)), desc=f"encode {corpus.name}", disable=not todo
        ):
            embs: list[PageEmbedding] = []
            for mini in batched(chunk, self.encode_batch):
                embs.extend(self.encoder.encode_images([corpus.image(i) for i in mini]))
            if self.cache is not None:
                self.cache.write_shard(list(chunk), embs)
            else:
                self.pages.update(zip(chunk, embs))
        if self.cache is not None:
            self.pages = self.cache.load(ids)
        self.page_ids = ids

    def page_embedding(self, corpus_id: int) -> PageEmbedding:
        return self.pages[corpus_id]

    # ---- queries ------------------------------------------------------------------------------
    def query_embeddings(
        self, queries: Sequence[Query], batch: int = 32
    ) -> dict[int, torch.Tensor]:
        """Encode queries once per process (and on disk if a cache is attached)."""
        if self.cache is not None and not self._query_cache:
            self._query_cache = self.cache.load_queries()
        todo = [q for q in queries if q.text not in self._query_cache]
        for mini in batched(todo, batch):
            for q, emb in zip(mini, self.encoder.encode_queries([x.text for x in mini])):
                self._query_cache[q.text] = emb.to(torch.float16).cpu()
        if todo and self.cache is not None:
            self.cache.save_queries(self._query_cache)
        return {q.query_id: self._query_cache[q.text] for q in queries}

    # ---- search -------------------------------------------------------------------------------
    def score(self, queries: Sequence[Query]) -> torch.Tensor:
        if not self.page_ids:
            raise RuntimeError("call index() first")
        q_embs = self.query_embeddings(queries)
        return maxsim_matrix(
            [q_embs[q.query_id] for q in queries],
            [self.pages[i].embeddings for i in self.page_ids],
            device=self.score_device,
            page_batch=self.page_batch,
        )

    def search(self, queries: Sequence[Query], k: int = 100) -> Run:
        scores = self.score(queries)
        return topk_from_scores(scores, [q.query_id for q in queries], self.page_ids, k)


EncoderFactory = Callable[[], MultiVectorEncoder]
