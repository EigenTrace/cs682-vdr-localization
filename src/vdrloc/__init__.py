"""vdrloc: evidence localization and zoom-in reranking for visual document retrievers on ViDoRe V3.

Package layout (each subpackage has one owner, see docs/TASKS.md):

- ``vdrloc.data``          dataset registry, loading ViDoRe V3, synthetic test corpus
- ``vdrloc.retrieval``     BM25, dense text, late-interaction (ColPali family) retrievers, cache, fusion
- ``vdrloc.localization``  patch attribution, page geometry, localization metrics, baselines
- ``vdrloc.rerank``        zoom-in reranking
- ``vdrloc.eval``          retrieval metrics, significance tests, per-type breakdowns
- ``vdrloc.viz``           heatmap overlays
- ``vdrloc.train``         LoRA fine-tuning starter (stretch goal)
"""

__version__ = "0.1.0"
