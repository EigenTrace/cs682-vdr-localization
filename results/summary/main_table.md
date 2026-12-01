| System | C.S. | HR | Pharma. | Fin. (EN) | Mean |
|---|---:|---:|---:|---:|---:|
| BM25 | 63.9 | 49.4 | 55.4 | 50.7 | 54.9 |
| BGE-M3 | 63.4 | 45.2 | 54.7 | 41.4↓ | 51.2 |
| ColSmol-256M | 61.0 | 49.6 | 54.4 | 54.5 | 54.9 |
| ColPali | 72.2↑ | 53.4 | 59.1↑ | 45.6↓ | 57.6 |
| ColQwen2.5 | **77.1↑** | **60.2↑** | **63.2↑** | **61.7↑** | **65.5** |
| RRF(BM25, ColQwen2.5) | 73.9↑ | 59.5↑ | 61.5↑ | 60.0↑ | 63.7 |
| RRF(BGE-M3, ColQwen2.5) | 73.3↑ | 55.6↑ | 61.2↑ | 55.7↑ | 61.5 |
| RRF(BM25, BGE-M3, ColQwen2.5) | 73.5↑ | 58.0↑ | 61.8↑ | 57.9↑ | 62.8 |
| RRF(BGE-M3, ColSmol-256M) | 65.1 | 51.5 | 58.5↑ | 52.0 | 56.8 |

ndcg@10 (x100). ↑ / ↓: significantly better / worse than BM25 (paired randomization test, Holm-corrected per corpus, p < 0.05). Bold: best in column. Mean: average over the corpora shown.
