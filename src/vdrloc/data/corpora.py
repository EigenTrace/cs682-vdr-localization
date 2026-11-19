"""Registry of the eight public ViDoRe V3 corpora and the subsets we run experiments on.

Facts below were checked against the Hugging Face datasets (Nov 2026) and Table 6 of the ViDoRe V3
paper (Loison et al., ACL 2026). Every query is released in six languages as separate rows with
their own ``query_id``; ``queries`` counts one language only.

Subset choice: Physics and Energy (and Finance-FR) are *French-language documents*, so their English
queries are translations. Our core subset therefore uses the four English-document corpora that fit
the Colab budget; the other four are the extension (and a cross-lingual check).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorpusInfo:
    name: str
    hf_repo: str
    doc_language: str  # language of the documents themselves ("en" or "fr")
    pages: int
    queries: int  # queries per language (= English queries)
    # nDCG@10 of ColQwen2.5 reported in ViDoRe V3 Table 1, for sanity checks. That table may average
    # over all query languages, so English-only numbers can differ by a few points. None = ambiguous.
    v3_colqwen25_ndcg10: float | None = None


CORPORA: dict[str, CorpusInfo] = {
    c.name: c
    for c in [
        CorpusInfo("computer_science", "vidore/vidore_v3_computer_science", "en", 1360, 215, 72.3),
        CorpusInfo("hr", "vidore/vidore_v3_hr", "en", 1110, 318, 51.2),
        CorpusInfo("pharmaceuticals", "vidore/vidore_v3_pharmaceuticals", "en", 2313, 364, 57.9),
        CorpusInfo("finance_en", "vidore/vidore_v3_finance_en", "en", 2942, 309, None),
        CorpusInfo("industrial", "vidore/vidore_v3_industrial", "en", 5244, 283, 41.3),
        CorpusInfo("physics", "vidore/vidore_v3_physics", "fr", 1674, 302, 45.9),
        CorpusInfo("energy", "vidore/vidore_v3_energy", "fr", 2225, 308, 59.7),
        CorpusInfo("finance_fr", "vidore/vidore_v3_finance_fr", "fr", 2384, 320, None),
    ]
}

SUBSETS: dict[str, list[str]] = {
    # Tune hyperparameters (zoom-in weight, crop size, top-k) here ONLY, then report on the others.
    "dev": ["computer_science"],
    # English-document corpora: ~7.7K pages, ~1.2K English queries.
    "core": ["computer_science", "hr", "pharmaceuticals", "finance_en"],
    "extension": ["industrial", "physics", "energy", "finance_fr"],
    "all": list(CORPORA),
    # Core minus the dev corpus: where tuned methods are reported.
    "core_test": ["hr", "pharmaceuticals", "finance_en"],
}


def resolve_corpora(names: list[str] | str) -> list[str]:
    """Expand subset names (``core``) and validate corpus names. Order is preserved, no duplicates."""
    if isinstance(names, str):
        names = [names]
    out: list[str] = []
    for name in names:
        expanded = SUBSETS.get(name, [name])
        for corpus in expanded:
            if corpus not in CORPORA and corpus != "synthetic":
                known = ", ".join(list(SUBSETS) + list(CORPORA))
                raise ValueError(f"Unknown corpus or subset {corpus!r}. Known: {known}")
            if corpus not in out:
                out.append(corpus)
    return out
