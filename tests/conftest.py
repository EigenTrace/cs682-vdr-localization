"""Shared fixtures. Everything here is offline and CPU-only."""

from __future__ import annotations

import pytest

from vdrloc.data.synthetic import make_synthetic_corpus
from vdrloc.retrieval.fake import FakeEncoder


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    """Every test writes into its own temporary $VDRLOC_HOME, never into ./workspace."""
    monkeypatch.setenv("VDRLOC_HOME", str(tmp_path / "workspace"))
    monkeypatch.delenv("VDRLOC_EMBEDDINGS", raising=False)
    return tmp_path / "workspace"


@pytest.fixture(scope="session")
def corpus():
    return make_synthetic_corpus(n_pages=8)


@pytest.fixture(scope="session")
def encoder():
    return FakeEncoder(grid=(16, 12), dim=64)
