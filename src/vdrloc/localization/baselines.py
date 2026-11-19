"""Localization baselines that need no retriever (RQ1). Owners: Member D (center, random), Member B (OCR).

- ``center_prior``: a Gaussian bump in the middle of the page. Evidence is often mid-page, so a
  method has to beat this to show it uses the query at all.
- ``random_heatmap``: uniform noise (the chance level).
- ``word_match_heatmap``: highlight OCR'd words that match query terms, weighted by IDF. Tests
  whether plain text matching already finds the evidence. Word boxes come from Tesseract
  (``ocr_words``; needs ``pip install -e ".[ocr]"`` and the ``tesseract`` binary, on Colab:
  ``!apt-get -qq install tesseract-ocr``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from PIL import Image

WordBox = tuple[str, tuple[float, float, float, float]]

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "according",
        "document",
        "documents",
        "page",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def center_prior(ny: int, nx: int, sigma: float = 0.3) -> torch.Tensor:
    ys = (torch.arange(ny) + 0.5) / ny - 0.5
    xs = (torch.arange(nx) + 0.5) / nx - 0.5
    d2 = ys[:, None] ** 2 + xs[None, :] ** 2
    return torch.exp(-d2 / (2 * sigma**2)).float()


def random_heatmap(ny: int, nx: int, rng: np.random.Generator) -> torch.Tensor:
    return torch.from_numpy(rng.random((ny, nx))).float()


def word_match_heatmap(
    query: str,
    words: Sequence[WordBox],
    ny: int,
    nx: int,
    width: int,
    height: int,
    idf: Mapping[str, float] | None = None,
) -> torch.Tensor:
    """Spread the IDF weight of every word matching a query term over the cells its box overlaps."""
    terms = set(tokenize(query))
    heat = torch.zeros(ny, nx)
    cw, ch = width / nx, height / ny
    for text, (x1, y1, x2, y2) in words:
        toks = [t for t in tokenize(text) if t in terms]
        if not toks:
            continue
        weight = sum((idf or {}).get(t, 1.0) for t in toks)
        c1, c2 = max(0, int(x1 // cw)), min(nx - 1, int(math.ceil(x2 / cw)) - 1)
        r1, r2 = max(0, int(y1 // ch)), min(ny - 1, int(math.ceil(y2 / ch)) - 1)
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                ox = max(0.0, min(x2, (c + 1) * cw) - max(x1, c * cw))
                oy = max(0.0, min(y2, (r + 1) * ch) - max(y1, r * ch))
                heat[r, c] += weight * ox * oy / (cw * ch)
    return heat


def idf_from_corpus(texts: Sequence[str]) -> dict[str, float]:
    df: dict[str, int] = {}
    for text in texts:
        for t in set(tokenize(text)):
            df[t] = df.get(t, 0) + 1
    n = len(texts)
    return {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}


def ocr_words(image: Image.Image, min_conf: float = 50.0) -> list[WordBox]:
    """Word boxes in page pixels via Tesseract."""
    import pytesseract

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    out: list[WordBox] = []
    for text, conf, x, y, w, h in zip(
        data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"]
    ):
        if text.strip() and float(conf) >= min_conf:
            out.append((text, (float(x), float(y), float(x + w), float(y + h))))
    return out
