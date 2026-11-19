"""A tiny synthetic corpus with known answers, for tests and the offline ``vdrloc smoke`` run.

Each page is a white image with words drawn in a grid. The exact word boxes are stored in
``image.info["words"]`` as ``[(word, (x1, y1, x2, y2)), ...]``; :class:`vdrloc.retrieval.fake.FakeEncoder`
reads them to produce embeddings, so a query built from a page's words retrieves that page and its
attribution peaks on those words. That lets every stage (retrieval, attribution, localization
metrics, zoom-in) be tested end to end on a CPU in seconds, with no downloads.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from vdrloc.data.corpus import CorpusData
from vdrloc.data.schema import EvidenceBox, Page, Qrel, Query

PAGE_W, PAGE_H = 400, 520
COLS, ROWS = 3, 8
WORD_W, WORD_H = 110, 40
_SYLLABLES = [
    "ka",
    "lo",
    "mi",
    "ra",
    "tu",
    "ve",
    "zo",
    "ni",
    "pe",
    "su",
    "do",
    "fa",
    "gi",
    "ho",
    "ju",
]


def _word(rng: random.Random) -> str:
    return "".join(rng.choice(_SYLLABLES) for _ in range(3))


def word_box(row: int, col: int) -> tuple[int, int, int, int]:
    x1 = 20 + col * 125
    y1 = 30 + row * 60
    return (x1, y1, x1 + WORD_W, y1 + WORD_H)


def render_page(words: list[tuple[str, tuple[int, int, int, int]]]) -> Image.Image:
    img = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(img)
    for text, (x1, y1, x2, y2) in words:
        draw.rectangle((x1, y1, x2, y2), outline=(180, 180, 180))
        draw.text((x1 + 8, y1 + 12), text, fill=(0, 0, 0))
    img.info["words"] = list(words)
    return img


def make_synthetic_corpus(n_pages: int = 8, keys_per_query: int = 2, seed: int = 0) -> CorpusData:
    """Build a corpus where query ``i`` asks for the two key words placed on page ``i``."""
    rng = random.Random(seed)
    vocab = sorted({_word(rng) for _ in range(400)})
    rng.shuffle(vocab)
    pages: dict[int, Page] = {}
    images: dict[int, Image.Image] = {}
    queries: dict[int, Query] = {}
    qrels: dict[int, list[Qrel]] = {}
    cursor = 0
    for pid in range(n_pages):
        slots = [(r, c) for r in range(ROWS) for c in range(COLS)]
        words = []
        for r, c in slots:
            words.append((vocab[cursor % len(vocab)], word_box(r, c)))
            cursor += 1
        # Key words: distinct, placed in a random spot on this page only.
        key_slots = rng.sample(range(len(slots)), keys_per_query)
        keys = [words[i] for i in key_slots]
        markdown = " ".join(w for w, _ in words)
        pages[pid] = Page("synthetic", pid, f"doc{pid // 4}", pid % 4, markdown)
        images[pid] = render_page(words)
        qid = pid
        content = "Table" if pid % 2 else "Text"
        queries[qid] = Query(
            corpus="synthetic",
            query_id=qid,
            text=" ".join(w for w, _ in keys),
            query_types=("extractive",) if pid % 2 == 0 else ("numerical",),
            query_format="keyword",
            content_types=(content,),
        )
        boxes = [EvidenceBox(0, *box) for _, box in keys]
        # A second annotator on even pages, boxing only the first key word.
        if pid % 2 == 0:
            boxes.append(EvidenceBox(1, *keys[0][1]))
        qrels[qid] = [Qrel(qid, pid, 2, (content,), tuple(boxes))]

    def loader(corpus_id: int) -> Image.Image:
        img = images[corpus_id].copy()
        img.info["words"] = list(images[corpus_id].info["words"])
        return img

    return CorpusData("synthetic", pages, queries, qrels, loader)
