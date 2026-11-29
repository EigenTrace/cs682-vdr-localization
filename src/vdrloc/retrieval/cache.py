"""Disk cache for page and query embeddings, safe against Colab disconnects. Owner: Member C.

Layout of one cache folder (``$VDRLOC_HOME/embeddings/<retriever>/<corpus>/``)::

    meta.json           which model produced these embeddings (checked on every open)
    manifest.json       list of shards, the page ids in each, and what it cost to encode them
    shard_00000.pt      up to ``shard_size`` PageEmbeddings, float16
    queries.pt          {query text: (Lq, D) float16}

Each shard is written to a temporary file and then renamed, and the manifest is updated after the
rename, so an interrupted run never leaves a half-written shard behind; rerunning just encodes the
pages that are missing.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import torch

from vdrloc.retrieval.late_interaction import PageEmbedding, check_finite

FORMAT_VERSION = 1


class EmbeddingCache:
    def __init__(self, root: str | Path, meta: dict | None = None, shard_size: int = 256):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self._check_meta(meta or {})
        self._manifest = self._read_manifest()

    # ---- metadata -----------------------------------------------------------------------------
    def _check_meta(self, meta: dict) -> None:
        path = self.root / "meta.json"
        meta = {"format": FORMAT_VERSION, **meta}
        if path.exists():
            old = json.loads(path.read_text())
            for key in ("format", "family", "checkpoint", "max_num_visual_tokens", "dtype"):
                if key in meta and key in old and meta[key] != old[key]:
                    if key == "dtype":  # readers (e.g. localize, zoom) must never delete the cache
                        raise ValueError(
                            f"Embedding cache {self.root} was built with dtype={old[key]!r}, but "
                            f"this run uses {meta[key]!r}. Rerun with --set dtype={old[key]} to use "
                            "these embeddings. Do not delete a shared cache."
                        )
                    raise ValueError(
                        f"Embedding cache {self.root} was built with {key}={old[key]!r}, "
                        f"but this run uses {meta[key]!r}. Use a different retriever name or delete the folder."
                    )
        else:
            path.write_text(json.dumps(meta, indent=2))

    def _read_manifest(self) -> dict:
        path = self.root / "manifest.json"
        if path.exists():
            return json.loads(path.read_text())
        return {"shards": []}

    def _write_manifest(self) -> None:
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(self._manifest))
        os.replace(tmp, self.root / "manifest.json")

    # ---- pages --------------------------------------------------------------------------------
    def ids(self) -> set[int]:
        return {i for shard in self._manifest["shards"] for i in shard["ids"]}

    def missing(self, ids: Sequence[int]) -> list[int]:
        have = self.ids()
        return [i for i in ids if i not in have]

    def write_shard(
        self, ids: Sequence[int], embs: Sequence[PageEmbedding], info: dict | None = None
    ) -> Path:
        """Save one shard. ``info`` (``encode_seconds``, ``device``, ``dtype``, ...) is kept in the
        manifest, so encoding cost survives disconnects and resumed runs."""
        if len(ids) != len(embs):
            raise ValueError("ids and embeddings differ in length")
        for i, e in zip(ids, embs):  # check what will be stored, i.e. after the fp16 cast
            check_finite(e.embeddings.to(torch.float16), f"embedding of page {i}")
        name = f"shard_{len(self._manifest['shards']):05d}.pt"
        payload = {
            "ids": [int(i) for i in ids],
            "embeddings": [e.embeddings.to(torch.float16).cpu().contiguous() for e in embs],
            "grid_index": [e.grid_index.to(torch.int32).cpu() for e in embs],
            "image_size": [tuple(e.image_size) for e in embs],
        }
        tmp = self.root / (name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, self.root / name)
        self._manifest["shards"].append({**(info or {}), "file": name, "ids": payload["ids"]})
        self._write_manifest()
        return self.root / name

    def load(self, ids: Sequence[int] | None = None) -> dict[int, PageEmbedding]:
        wanted = set(ids) if ids is not None else None
        out: dict[int, PageEmbedding] = {}
        for shard in self._manifest["shards"]:
            if wanted is not None and not wanted.intersection(shard["ids"]):
                continue
            payload = torch.load(self.root / shard["file"], map_location="cpu", weights_only=True)
            for i, emb, grid, size in zip(
                payload["ids"], payload["embeddings"], payload["grid_index"], payload["image_size"]
            ):
                if wanted is None or i in wanted:
                    out[i] = PageEmbedding(emb, grid.long(), tuple(size))
        if wanted is not None and len(out) != len(wanted):
            missing = sorted(wanted - set(out))[:10]
            raise KeyError(
                f"{len(wanted) - len(out)} page(s) not in cache {self.root}, e.g. {missing}"
            )
        return out

    # ---- queries ------------------------------------------------------------------------------
    def load_queries(self) -> dict[str, torch.Tensor]:
        path = self.root / "queries.pt"
        return torch.load(path, map_location="cpu", weights_only=True) if path.exists() else {}

    def save_queries(self, queries: dict[str, torch.Tensor]) -> None:
        for text, emb in queries.items():
            check_finite(emb.to(torch.float16), f"embedding of query {text[:60]!r}")
        tmp = self.root / "queries.pt.tmp"
        torch.save({k: v.to(torch.float16).cpu() for k, v in queries.items()}, tmp)
        os.replace(tmp, self.root / "queries.pt")

    def shard_info(self) -> list[dict]:
        """One manifest entry per shard (a copy)."""
        return [dict(shard) for shard in self._manifest["shards"]]

    def page_bytes(self) -> int:
        """Bytes on disk of the page shards only (query embeddings excluded)."""
        return sum((self.root / s["file"]).stat().st_size for s in self._manifest["shards"])

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("*.pt"))
