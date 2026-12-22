# Step 12: submission package (22 Dec 2026)

- `README.md` rewritten for the final project (Dense-Guided Query Expansion, results, data,
  how to run and reproduce every table and figure, GPU jobs).
- New `CODE_STRUCTURE.md`: what every folder and file is used for.
- Docstrings of `src/dgqe/__init__.py` and `src/dgqe/method/pipeline.py`, the package
  description in `pyproject.toml`, and two figure-script docstrings now use the final name and
  describe the final configuration. No code behaviour changed (33 tests pass).

## Zip (`../DGQE_Group1_submission.zip`, outside the repository, 55 MB, 422 files)

Contains, under `DGQE_Group1/`:
- all files tracked by git (working tree, including the uncommitted report changes) and
  `CODE_STRUCTURE.md`;
- per run: `runs/*/results.md`, `results.json`, `per_query.json` and `diagnostics/*.jsonl`;
- the small caches `cache/ce_*.json` (cross-encoder scores, including bge) and
  `cache/morph_*.json` (Zeyrek analyses).

Left out: `data/` (downloaded by the scripts), the document embeddings (`cache/emb_*.npy`,
about 400 MB), the TREC rankings (`runs/*/runs/`, about 10 GB), the raw Colab download zip
(its files are in `colab/outputs/`), the long report `report/main.*`, the interim report and
the proposal PDF, `presentation/` and `report-instructions.md`.

Check: unpacked in a fresh folder, `PYTHONPATH=src python -m pytest -q` passes (33 tests) and
`report/figures/make_results_table.py` regenerates `results_table.tex` identically.

