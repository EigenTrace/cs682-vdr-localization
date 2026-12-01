| System | C.S. | HR | Pharma. | Fin. (EN) | Mean |
|---|---:|---:|---:|---:|---:|
| ColQwen2.5 | **77.1** | **60.2** | **63.2** | **61.7** | **65.5** |
| RRF(BM25, ColQwen2.5) | 73.9↓ | 59.5 | 61.5 | 60.0 | 63.7 |
| RRF(BGE-M3, ColQwen2.5) | 73.3↓ | 55.6↓ | 61.2 | 55.7↓ | 61.5 |
| RRF(BM25, BGE-M3, ColQwen2.5) | 73.5↓ | 58.0 | 61.8 | 57.9↓ | 62.8 |

ndcg@10 (x100). ↑ / ↓: significantly better / worse than ColQwen2.5 (paired randomization test, Holm-corrected per corpus, p < 0.05). Bold: best in column. Mean: average over the corpora shown.
