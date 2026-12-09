"""Late-interaction (ColBERT-style) retrieval over page images. Owner: Member C.

A page is a bag of token vectors ``d_j`` and a query a bag of token vectors ``q_i``. The page score
is MaxSim: for each query token take its best-matching page token, then sum over query tokens.

Every page embedding also records *where* each image-patch token sits on the page (``grid_index``),
which is what the localization code (``vdrloc.localization``) needs to turn scores into heatmaps.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from PIL import Image
from tqdm.auto import tqdm

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import Query
from vdrloc.retrieval.base import Run, topk_from_scores
from vdrloc.utils import batched, device_name, get_logger, resolve_device

log = get_logger(__name__)


def check_finite(tensor: torch.Tensor, what: str) -> None:
    """Fail loudly on NaN / inf, which would otherwise corrupt rankings without any error."""
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(
            f"{what} contains NaN or inf. The usual cause is fp16 overflow: rerun with "
            "--set dtype=bfloat16 (or float32) and a fresh embedding cache."
        )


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
        check_finite(self.embeddings, "page embedding")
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


class CacheOnlyEncoder:
    """Stands in for a real model when every page and query is already in the embedding cache.

    Lets CPU-only machines run localization, search and analysis from shared caches without
    downloading or loading the model; asking it to encode anything is an error.
    """

    def __init__(self, name: str):
        self.name = name

    def _missing(self, what: str):
        raise RuntimeError(
            f"{self.name}: cache_only is set but {what} are missing from the embedding cache; "
            "encode them with the real model first (drop cache_only)."
        )

    def encode_images(self, images: Sequence[Image.Image]) -> list[PageEmbedding]:
        self._missing(f"{len(images)} page(s)")

    def encode_queries(self, texts: Sequence[str]) -> list[torch.Tensor]:
        self._missing(f"{len(texts)} query embedding(s)")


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
        self.pages_encoded = 0  # by this object, i.e. not found in the cache
        self._shard_log: list[dict] = []  # encode cost per chunk when there is no cache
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
            t0 = time.perf_counter()  # includes decoding page images, excludes the shard write
            for mini in batched(chunk, self.encode_batch):
                embs.extend(self.encoder.encode_images([corpus.image(i) for i in mini]))
            info = {"encode_seconds": round(time.perf_counter() - t0, 3), **self._hardware()}
            self.pages_encoded += len(chunk)
            if self.cache is not None:
                self.cache.write_shard(list(chunk), embs, info=info)
            else:
                self._shard_log.append({**info, "ids": list(chunk)})
                self.pages.update(zip(chunk, embs))
        if self.cache is not None:
            self.pages = self.cache.load(ids)
        self.page_ids = ids

    def page_embedding(self, corpus_id: int) -> PageEmbedding:
        return self.pages[corpus_id]

    # ---- cost ---------------------------------------------------------------------------------
    def _hardware(self) -> dict:
        info: dict = {"encode_batch": self.encode_batch}
        device = getattr(self.encoder, "device", None)
        if device is not None:
            info["device"] = device_name(torch.device(device))
        dtype = getattr(self.encoder, "dtype", None)
        if dtype is not None:
            info["dtype"] = str(dtype).removeprefix("torch.")
        if getattr(self.encoder, "low_vram", False):
            info["low_vram"] = True
        return info

    def index_cost(self) -> dict:
        """Cost of encoding the pages, summed over every run that contributed to the cache.

        Unlike the wall time of :meth:`index` (near zero when the pages are already cached), this
        stays correct after disconnects and resumes. ``pages_timed`` counts the pages that have a
        recorded time; shards written before timing was recorded are left out of the rate.
        """
        shards = self.cache.shard_info() if self.cache is not None else self._shard_log
        timed = [s for s in shards if "encode_seconds" in s]
        n_timed = sum(len(s["ids"]) for s in timed)
        seconds = sum(s["encode_seconds"] for s in timed)
        out: dict = {
            "pages_encoded_this_run": self.pages_encoded,
            "pages_timed": n_timed,
            "encode_seconds": round(seconds, 2),
            "pages_per_second": round(n_timed / seconds, 4) if seconds > 0 else None,
        }
        for key in ("device", "dtype"):
            values = sorted({str(s[key]) for s in timed if key in s})
            if values:
                out[f"encode_{key}"] = ", ".join(values)
        if self.cache is not None:
            n_cached = len(self.cache.ids())
            if n_cached:
                out["embedding_mb_per_page"] = round(self.cache.page_bytes() / n_cached / 2**20, 4)
        return out

    def query_latency(self, queries: Sequence[Query], n: int = 20) -> dict:
        """Median time to answer one query: encode it (no query cache), then score all pages.

        Queries run one at a time, as in live search, after one untimed warm-up. Page embeddings
        are already in memory; moving them to the scoring device is part of the scoring time.
        """
        if not self.page_ids:
            raise RuntimeError("call index() first")
        sample = list(queries)[:n]
        if not sample:
            return {}
        pages = [self.pages[i].embeddings for i in self.page_ids]

        def timed(text: str) -> tuple[float, float]:
            t0 = time.perf_counter()
            emb = self.encoder.encode_queries([text])[0]
            t1 = time.perf_counter()
            maxsim_matrix([emb], pages, device=self.score_device, page_batch=self.page_batch)
            return t1 - t0, time.perf_counter() - t1

        timed(sample[0].text)  # warm-up
        times = [timed(q.text) for q in sample]
        return {
            "query_latency_ms": round(1000 * statistics.median(e + s for e, s in times), 1),
            "query_encode_ms": round(1000 * statistics.median(e for e, _ in times), 1),
            "query_score_ms": round(1000 * statistics.median(s for _, s in times), 1),
            "latency_queries": len(times),
        }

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
