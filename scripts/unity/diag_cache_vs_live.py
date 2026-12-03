"""Where does live re-encoding differ from the cached page embeddings? (RQ3 sanity follow-up)

For a few dev pages (the worst ones of the full-mode sanity check plus some others) compare the
cached page embedding with the page re-encoded now, alone (batch 1) and in a batch of 2 next to
another page. Also re-score with today's query embedding against the cached pages, to split the
gap between query-side and page-side differences.

    python scripts/unity/diag_cache_vs_live.py configs/retrievers/colqwen2_5.yaml
"""

from __future__ import annotations

import json
import sys

import torch

from vdrloc.config import load_config
from vdrloc.data import load_corpus
from vdrloc.paths import results_dir
from vdrloc.retrieval.base import read_trec
from vdrloc.retrieval.factory import build_retriever
from vdrloc.retrieval.late_interaction import maxsim

cfg = load_config(sys.argv[1])
corpus = load_corpus("computer_science")
r = build_retriever(cfg, corpus.name)
enc = r.encoder
print(
    "GPU:",
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "dtype:",
    enc.dtype,
)

# (query, page) pairs from the sanity check: the worst ones and a few normal ones
pairs = [(10, 1299), (15, 146), (0, 146), (13, 834), (6, 544), (6, 703), (4, 1282), (9, 413)]
details = results_dir(corpus.name, f"{r.name}__zoom_full_k10_f0.1_w1_crop-{r.name}")
with open(details / "zoom_details.jsonl") as f:
    rows = [json.loads(line) for line in f if line.strip()]
seen = {(a, b) for a, b in pairs}
pairs += [
    (d["query_id"], d["corpus_id"]) for d in rows if (d["query_id"], d["corpus_id"]) not in seen
][:8:2]
pages = sorted({p for _, p in pairs})
r.index(corpus, page_ids=pages)
cached = {p: r.page_embedding(p).embeddings.float() for p in pages}

live1 = {p: enc.encode_images([corpus.image(p)])[0].embeddings.float() for p in pages}
live2 = {}
for i, p in enumerate(pages):  # batch of 2 with a neighbour of another size
    other = pages[(i + 1) % len(pages)]
    live2[p] = enc.encode_images([corpus.image(p), corpus.image(other)])[0].embeddings.float()


def tok_cos(a, b):
    if a.shape != b.shape:
        return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    c = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    return f"mean {c.mean():.5f} min {c.min():.4f}"


print(
    "\npage  size        cached-vs-live(b1)              cached-vs-live(b2)              live b1-vs-b2"
)
for p in pages:
    print(
        p,
        corpus.image(p).size,
        "|",
        tok_cos(cached[p], live1[p]),
        "|",
        tok_cos(cached[p], live2[p]),
        "|",
        tok_cos(live1[p], live2[p]),
    )

base = read_trec(results_dir(corpus.name, r.name) / "run.trec")
qids = sorted({q for q, _ in pairs})
q_cached = r.query_embeddings([corpus.queries[q] for q in qids])  # disk cache if present
q_live = dict(zip(qids, enc.encode_queries([corpus.queries[q].text for q in qids])))
print("\nquery embeddings, cached vs live:")
for q in qids:
    print(q, tok_cos(q_cached[q].float(), q_live[q].float()))

print("\nqid page | run.trec | qc x cached | qc x live b1 | qc x live b2 | ql x cached")
for q, p in pairs:
    qc, ql = q_cached[q].float(), q_live[q].float()
    print(
        q,
        p,
        "|",
        f"{base[str(q)].get(str(p), float('nan')):.3f}",
        "|",
        f"{maxsim(qc, cached[p]):.3f}",
        "|",
        f"{maxsim(qc, live1[p]):.3f}",
        "|",
        f"{maxsim(qc, live2[p]):.3f}",
        "|",
        f"{maxsim(ql, cached[p]):.3f}",
    )
