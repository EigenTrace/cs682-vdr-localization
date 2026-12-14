# Notebooks

Notebooks are thin: they set up Colab and call `vdrloc` commands or package functions. Anything
another person might rerun belongs in `src/vdrloc/` with a test.

- `00_colab_quickstart.ipynb`: setup for every Colab session (GPU check, Drive, clone, install,
  smoke test, a first real run). Start here.
- `a-integration.ipynb`: Member A. Collects everyone's `results/`, rebuilds missing visual runs
  from the shared caches, and writes the main results table and summary CSVs.
- `c-visual-retrieval.ipynb`: Member C. Encodes the core corpora with ColQwen2.5, ColSmol and
  ColPali on an L4, records encoding cost, and fills the shared embedding cache.
- `CS682_BGE_M3_Colab.ipynb`: Member B. Runs the BGE-M3 text baseline on the four core corpora.
- Personal notebooks: `notebooks/<member letter>-<topic>.ipynb`, e.g. `d-overlay-gallery.ipynb`.

Only `00_colab_quickstart.ipynb` is set up for people outside the team. The other notebooks were
written while the repository was private: they read a `GITHUB_TOKEN` Colab secret to clone and
expect a *My Drive* shortcut to the team's shared folder ([docs/COLAB.md](../docs/COLAB.md)).
- Commit notebooks **without outputs** (the `nbstripout` pre-commit hook strips them for local
  commits; in Colab use *Edit → Clear all outputs* before saving to GitHub).
