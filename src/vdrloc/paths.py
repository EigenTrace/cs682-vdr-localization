"""Where large files live.

Everything big (Hugging Face cache, page embeddings, runs, figures) goes under one workspace folder,
``$VDRLOC_HOME``. Page embeddings can live elsewhere: see :func:`embeddings_root`. Locally it defaults to ``./workspace`` (git-ignored). On Colab, point it at a Google
Drive folder so embeddings survive a disconnected runtime::

    import os
    os.environ["VDRLOC_HOME"] = "/content/drive/MyDrive/cs682-vdr/workspace"
"""

from __future__ import annotations

import os
import re
from pathlib import Path


def workspace() -> Path:
    """Root folder for all generated artifacts (created on first use)."""
    root = os.environ.get("VDRLOC_HOME")
    path = Path(root).expanduser() if root else Path.cwd() / "workspace"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _subdir(*parts: str) -> Path:
    path = workspace().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def embeddings_root() -> Path:
    """Folder holding every embedding cache.

    ``$VDRLOC_EMBEDDINGS`` if set, else ``$VDRLOC_HOME/embeddings``. Set it to read a cache you may
    not write to (the team's view-only Drive folder) while your own outputs go to ``$VDRLOC_HOME``::

        os.environ["VDRLOC_EMBEDDINGS"] = "/content/drive/MyDrive/cs682-vdr/workspace/embeddings"
        os.environ["VDRLOC_HOME"] = "/content/drive/MyDrive/vdr-mine"   # writable

    A complete cache is only read, never written (see ``EmbeddingCache``).
    """
    root = os.environ.get("VDRLOC_EMBEDDINGS")
    return Path(root).expanduser() if root else workspace() / "embeddings"


def embeddings_dir(retriever: str, corpus: str) -> Path:
    """Cached page/query embeddings for one retriever on one corpus."""
    path = embeddings_root() / slug(retriever) / corpus
    if not path.is_dir():  # an existing (possibly read-only) cache folder is left untouched
        path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir(corpus: str, name: str) -> Path:
    """Run files, metrics and localization outputs for one system on one corpus."""
    return _subdir("results", corpus, slug(name))


def figures_dir() -> Path:
    return _subdir("figures")


def hf_cache_dir() -> Path | None:
    """Hugging Face datasets cache. ``None`` means the library default (or ``$HF_HOME``)."""
    root = os.environ.get("VDRLOC_HF_CACHE")
    return Path(root).expanduser() if root else None


def slug(name: str) -> str:
    """Filesystem-safe name: ``vidore/colqwen2.5-v0.2`` -> ``vidore_colqwen2.5-v0.2``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
