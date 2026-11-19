"""Typed records for pages, queries, relevance labels and evidence boxes.

Field meanings follow the ViDoRe V3 release:

- ``qrels.score``: graded relevance, 1 = critically relevant, 2 = fully relevant (0 = not relevant)
- ``qrels.bounding_boxes``: rectangles in *original page pixels*, one list per (query, page),
  each tagged with the annotator who drew it (0 or 1). Pages usually have one annotator, some two.
- ``content_type``: Text, Table, Chart, Infographic, Image, Other (plus "N/A (If relevance score=0)")
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvidenceBox:
    annotator: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def clipped(self, page_width: int, page_height: int) -> EvidenceBox:
        """Clamp to the page and fix swapped corners."""
        x1, x2 = sorted((self.x1, self.x2))
        y1, y2 = sorted((self.y1, self.y2))
        return EvidenceBox(
            self.annotator,
            min(max(x1, 0), page_width),
            min(max(y1, 0), page_height),
            min(max(x2, 0), page_width),
            min(max(y2, 0), page_height),
        )

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class Page:
    corpus: str
    corpus_id: int
    doc_id: str
    page_number: int
    markdown: str


@dataclass(frozen=True)
class Query:
    corpus: str
    query_id: int
    text: str
    language: str = "english"
    query_types: tuple[str, ...] = ()
    query_format: str = ""
    content_types: tuple[str, ...] = ()
    answer: str = ""


@dataclass(frozen=True)
class Qrel:
    query_id: int
    corpus_id: int
    score: int
    content_types: tuple[str, ...] = ()
    boxes: tuple[EvidenceBox, ...] = field(default_factory=tuple)

    def boxes_by_annotator(self) -> dict[int, list[EvidenceBox]]:
        groups: dict[int, list[EvidenceBox]] = defaultdict(list)
        for box in self.boxes:
            groups[box.annotator].append(box)
        return dict(groups)
