"""Where large files live.

Everything big (Hugging Face cache, page embeddings, runs, figures) goes under one workspace folder,
``$VDRLOC_HOME``. Locally it defaults to ``./workspace`` (git-ignored). On Colab, point it at a Google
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


def embeddings_dir(retriever: str, corpus: str) -> Path:
    """Cached page/query embeddings for one retriever on one corpus."""
    return _subdir("embeddings", slug(retriever), corpus)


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
