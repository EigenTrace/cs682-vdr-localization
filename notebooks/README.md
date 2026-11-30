# Notebooks

Notebooks are thin: they set up Colab and call `vdrloc` commands or package functions. Anything
another person might rerun belongs in `src/vdrloc/` with a test.

- `00_colab_quickstart.ipynb`: setup for every Colab session (GPU check, Drive, clone, install,
  smoke test, a first real run). Start here.
- `a-integration.ipynb`: Member A. Collects everyone's `results/`, rebuilds missing visual runs
  from the shared caches, and writes the main results table and summary CSVs.
- Personal notebooks: `notebooks/<member letter>-<topic>.ipynb`, e.g. `d-overlay-gallery.ipynb`.
- Commit notebooks **without outputs** (the `nbstripout` pre-commit hook strips them for local
  commits; in Colab use *Edit → Clear all outputs* before saving to GitHub).
