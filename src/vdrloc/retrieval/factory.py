"""Build a retriever from a YAML config (``configs/retrievers/*.yaml``).

Config keys by ``type``:

- ``bm25``:             k1, b, stopwords
- ``dense_text``:       model, batch_size, max_length, device
- ``late_interaction``: family, checkpoint, dtype, device, max_num_visual_tokens, low_vram, encode_batch,
                        page_batch, cache_only (read pages and queries from the embedding cache
                        only: no model is loaded, and anything missing from the cache is an error)
- ``fake``:             grid, dim (synthetic smoke tests only)
"""

from __future__ import annotations

from typing import Any

from vdrloc.paths import embeddings_dir


def build_retriever(cfg: dict[str, Any], corpus_name: str, use_cache: bool = True):
    kind = cfg.get("type")
    name = cfg.get("name") or kind
    if kind == "bm25":
        from vdrloc.retrieval.bm25 import BM25Retriever

        return BM25Retriever(
            name=name,
            k1=cfg.get("k1", 1.5),
            b=cfg.get("b", 0.75),
            stopwords=cfg.get("stopwords", "en"),
        )
    if kind == "dense_text":
        from vdrloc.retrieval.dense_text import DenseTextRetriever

        return DenseTextRetriever(
            name=name,
            model_name=cfg.get("model", "BAAI/bge-m3"),
            batch_size=cfg.get("batch_size", 16),
            max_length=cfg.get("max_length", 1024),
            device=cfg.get("device"),
        )
    if kind in ("late_interaction", "fake"):
        from vdrloc.retrieval.cache import EmbeddingCache
        from vdrloc.retrieval.late_interaction import LateInteractionRetriever

        if kind == "fake":
            from vdrloc.retrieval.fake import FakeEncoder

            encoder = FakeEncoder(
                name=name, grid=tuple(cfg.get("grid", (16, 12))), dim=cfg.get("dim", 64)
            )
            meta = {"family": "fake"}
        elif cfg.get("cache_only"):
            from vdrloc.retrieval.colpali import DEFAULT_CHECKPOINTS
            from vdrloc.retrieval.late_interaction import CacheOnlyEncoder

            encoder = CacheOnlyEncoder(name)
            # No dtype here: the cache may have been written in bf16 or fp32 by whoever encoded it.
            meta = {
                "family": cfg["family"],
                "checkpoint": cfg.get("checkpoint") or DEFAULT_CHECKPOINTS.get(cfg["family"]),
                "max_num_visual_tokens": cfg.get("max_num_visual_tokens"),
            }
        else:
            from vdrloc.retrieval.colpali import ColEncoder

            encoder = ColEncoder(
                family=cfg["family"],
                checkpoint=cfg.get("checkpoint"),
                device=cfg.get("device", "auto"),
                dtype=cfg.get("dtype", "auto"),
                max_num_visual_tokens=cfg.get("max_num_visual_tokens"),
                name=name,
                low_vram=cfg.get("low_vram", False),
            )
            meta = {
                "family": cfg["family"],
                "checkpoint": encoder.checkpoint,
                "max_num_visual_tokens": cfg.get("max_num_visual_tokens"),
                # model precision: pages encoded in fp16 and bf16 must not share a cache
                "dtype": str(encoder.dtype).removeprefix("torch."),
            }
        cache = EmbeddingCache(embeddings_dir(name, corpus_name), meta=meta) if use_cache else None
        return LateInteractionRetriever(
            encoder,
            cache=cache,
            name=name,
            encode_batch=cfg.get("encode_batch", 4),
            score_device=cfg.get("score_device", "auto"),
            page_batch=cfg.get("page_batch", 256),
        )
    raise ValueError(f"Unknown retriever type {kind!r} in config")
