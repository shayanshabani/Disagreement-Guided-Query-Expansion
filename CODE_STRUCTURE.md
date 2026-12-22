# Code Structure

This file describes what every folder and file of the DGQE project is used for. For
installation and usage, see [`README.md`](README.md); for the method and the results, see
[`report/final_report.pdf`](report/final_report.pdf).

The project is a Python package (`src/dgqe`) driven by YAML configs (`configs/`) and
command-line scripts (`scripts/`). A run of `scripts/run_experiment.py <config>` goes through
these steps:

```
config (configs/*.yaml)
  └─ experiment.py: load the dataset, build the SearchContext (indexes, models, caches)
       └─ baselines/registry.py: build every system listed in the config
            ├─ retrieval/ (BM25, dense, fusion, cross-encoder)
            ├─ feedback/  (RM3, Rocchio, term statistics)
            └─ method/    (DGQE: pool, soft weights, term scoring, MMR, search)
       └─ evaluation/ (metrics, robustness, significance) → runs/<experiment>/
```

---

## Top level

| File | Purpose |
|---|---|
| `README.md` | Project overview, installation, data, how to run and reproduce the report |
| `CODE_STRUCTURE.md` | This file |
| `pyproject.toml` | Package metadata and dependencies; `pip install -e .` installs `dgqe` from `src/` |
| `requirements.txt` | Dependencies for `pip install -r` (adds matplotlib for the figures and pytest) |
| `.gitignore` | Keeps data, caches, run outputs, large GPU archives and local files out of git |

## `src/dgqe/` — the Python package

| File | Purpose |
|---|---|
| `__init__.py` | Package description and version |
| `context.py` | `SearchContext`: holds the dataset, the BM25 field indexes, the dense retriever and the cross-encoder, and caches per-query rankings (lexical, dense, hybrid) and cross-encoder scores (saved to `cache/ce_*.json`) so that all systems of a run share them |
| `experiment.py` | Config-driven runner: loads a config, builds the context, runs the systems, computes metrics, robustness and Holm-corrected tests, and writes `results.md/json`, `per_query.json`, TREC runs and diagnostics |
| `analysis.py` | Pilot ("oracle") analysis: which relevant documents are found by BM25 only, dense only, both or neither |

### `src/dgqe/data/`

| File | Purpose |
|---|---|
| `loaders.py` | Loads a BEIR-format collection (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`), with options for the split, titles and a query limit |

### `src/dgqe/text/` — text analysis

| File | Purpose |
|---|---|
| `tokenize.py` | Language-aware lowercasing (Turkish I→ı, İ→i), tokenisation, removal of suffixes after an apostrophe (*İstanbul'da* → *istanbul*) |
| `stopwords.py` | English and Turkish stopword lists |
| `normalizers.py` | Term normalisers (surface form, prefix truncation such as F5, character n-grams, a generic lemma hook) and the `Analyzer` that turns text into index terms |
| `morphology.py` | Turkish morphological normalisers: Zeyrek stem and root (with a rule for ambiguous analyses) and Snowball; analyses are cached in `cache/morph_*.json` |

### `src/dgqe/retrieval/` — retrieval models

| File | Purpose |
|---|---|
| `base.py` | Shared types (`Ranking`, `Run`) and ranking helpers (top-k, ranked ids, rank positions) |
| `bm25.py` | BM25 over a scipy sparse matrix with *weighted* queries (k1 = 0.9, b = 0.4), plus the term statistics that feedback needs (term counts, document length, IDF, collection probability) |
| `dense.py` | Bi-encoder retrieval (multilingual E5) with exact inner-product search; document embeddings are cached in `cache/emb_*.npy` |
| `fusion.py` | Reciprocal rank fusion (RRF, k = 60) and CombSUM |
| `rerank.py` | Cross-encoder scorer (raw logits and probabilities), `PrecomputedScorer` for scores computed on a GPU, and `apply_rerank` for the reranking baselines |

### `src/dgqe/feedback/` — classical feedback

| File | Purpose |
|---|---|
| `term_stats.py` | Weighted feedback language model `Σ_d w_d tf(t,d)/|d|`, document frequencies, weight normalisation and query interpolation `(1 − α) q + α e` (shared by RM3 and DGQE) |
| `rm3.py` | RM3 pseudo-relevance feedback from the BM25 top documents |
| `rocchio.py` | Rocchio feedback in embedding space (dense PRF on the query vector) |

### `src/dgqe/method/` — the proposed method

| File | Purpose |
|---|---|
| `pipeline.py` | **DGQE end to end** (Algorithm 1 of the report): feedback pool, cross-encoder weights, per-field term scoring and MMR selection, expanded BM25 search, RRF and the optional fusion with the dense run; also the ablation variants of the proposal (disagreement pool, gate, two sources, negative feedback, bidirectional) |
| `evidence.py` | Turns cross-encoder logits into feedback: soft weights (softmax with temperature, the final setting) or hard thresholds (absolute or anchor-relative), with optional negative passages |
| `term_scoring.py` | Candidate terms (in at least two feedback passages, not query terms, minimum length) and term scores: the KL contribution `p log⁺(p / p_coll)` (final) and the IDF score of the proposal (ablation) |
| `selection.py` | MMR term selection: scores divided by the maximum, similarity = mean of co-occurrence cosine and character-trigram Jaccard |
| `disagreement.py` | Rank-biased overlap (RBO), the feedback pools (dense top-k, lexical top-k, disagreement, agreement, both) and the disagreement gate used in the ablations |

### `src/dgqe/baselines/`

| File | Purpose |
|---|---|
| `registry.py` | Builds every system from its config entry (`type`): BM25 and lexical RRF, RM3, dense, dense Rocchio, hybrid RRF, cross-encoder reranking, query2doc, HyDE, LLM-feedback methods (CSQE, KEQE, Q2D/PRF, CoT/PRF) and DGQE |

### `src/dgqe/generation/` — LLM text for the baselines

| File | Purpose |
|---|---|
| `base.py` | `Generator` interface, the English and Turkish prompts of HyDE / query2doc, and a keyword provider hook |
| `hf_causal.py` | Generator backed by a Hugging Face chat model (for small local runs) |
| `file_generator.py` | Replays texts that were generated on a GPU (`colab/outputs/*.jsonl`), so the LLM baselines run on a laptop |
| `feedback_prompts.py` | Prompts and output parsers of CSQE (from the authors' code) and Q2D/PRF, CoT/PRF (Jagerman et al. 2023), in English and our Turkish translation |
| `diffusion.py` | Interface for a diffusion-LM generator from the proposal (not implemented; see the report, "Changes from the proposal") |

### `src/dgqe/evaluation/`

| File | Purpose |
|---|---|
| `metrics.py` | Per-query nDCG@k, MRR@k, Recall@k, P@k and MAP (trec_eval conventions) |
| `robustness.py` | Robustness index and win/tie/loss counts against a reference system |
| `significance.py` | Two-sided paired randomization test (10⁴ permutations, seed 13) and Holm correction |

### `src/dgqe/utils/`

| File | Purpose |
|---|---|
| `io.py` | TREC run files and JSON helpers |

## `scripts/` — command-line tools

| Script | Purpose |
|---|---|
| `download_beir.py` | Downloads a BEIR collection (UKP server, Hugging Face fallback) into `data/<name>/` |
| `prepare_hf_beir.py` | Downloads a BEIR-layout collection from Hugging Face (e.g. `selmanbaysan/nfcorpus-tr`, `fiqa-tr`) |
| `prepare_ragturk.py` | Converts RAGTurk to BEIR format (earlier phase) |
| `split_queries.py` | Builds the NFCorpus tune (500) and held-out (1,524) query sets from the training split without near-duplicates |
| `run_experiment.py` | Runs the systems of a config and writes all outputs (main entry point) |
| `evaluate_runs.py` | Re-scores saved TREC run files against qrels |
| `compare_runs.py` | Planned comparisons between systems of different runs on the same queries (paired tests, Holm) |
| `rerank_study.py` | Reranking baselines (top-10 / top-100) with the same cross-encoder as DGQE, from saved runs and scores |
| `expansion_analysis.py` | Gain of each expansion method by query disagreement group |
| `oracle_analysis.py` | Runs the pilot analysis of `analysis.py` for a config |
| `export_latex_table.py` | Converts `results.json` into LaTeX table rows |
| `export_colab_inputs.py` | Inputs for the Colab notebook (prompts and cross-encoder pairs) |
| `import_colab_outputs.py` | Imports the Colab outputs into the local caches |
| `export_rerank_inputs.py` | Inputs for the top-100 reranking notebook |
| `export_fiqa_inputs.py` | Package for the FiQA GPU server job |
| `import_fiqa_outputs.py` | Imports FiQA embeddings and cross-encoder scores into the caches |
| `export_llm_feedback_inputs.py` | Requests for the CSQE and LLM-PRF server job (feedback documents from the frozen first stages) |
| `clean_llm_feedback.py` | Builds the "clean text" CSQE check (replaces the Turkish KEQE passages that contain Chinese characters) |

## `configs/` — experiments

Each YAML file defines the dataset, split, lexical fields, models and systems of one
experiment. The header comment of each file states its purpose and what was fixed before
it was run.

| Configs | Purpose |
|---|---|
| `nfcorpus_tr_heldout.yaml`, `nfcorpus_heldout_notitle.yaml` | Main results, Turkish and English NFCorpus held-out (1,524 queries) |
| `nfcorpus_tr_gpu_{tune,heldout}.yaml`, `nfcorpus_notitle_gpu_{tune,heldout}.yaml` | bge cross-encoder (temperature checked on tune), query2doc and HyDE |
| `nfcorpus_tr_gpu14b_{tune,heldout}.yaml` | Turkish query2doc / HyDE with the 14B model (check) |
| `*_llmfb.yaml`, `*_llmfb_clean.yaml` | CSQE, KEQE, Q2D/PRF and CoT/PRF; clean-text check |
| `fiqa_{tr,en}_test.yaml`, `fiqa_{tr,en}_test_bge.yaml`, `fiqa_{tr,en}_test_llm.yaml` | FiQA (second domain), both cross-encoders, LLM baselines |
| `nfcorpus_dev_expansion.yaml`, `nfcorpus_test_expansion.yaml` | English development and test study: parameter selection and design choices |
| `nfcorpus_{tune,heldout}_two_source.yaml` | Feedback sources (dense, BM25, disagreement, both) |
| `nfcorpus_tr_tune.yaml` | Turkish lexical fields and RM3 setting chosen on the tune queries |
| `nfcorpus_tr_heldout_surface.yaml`, `nfcorpus_tr_heldout_rootpos.yaml` | Morphology: surface forms only; corrected Zeyrek root rule |
| `scifact_*.yaml`, `ragturk_*.yaml`, `turkish_template.yaml` | Earlier phase (SciFact, SciFact-TR, RAGTurk), smoke tests and a template for new Turkish collections |

## `tests/`

| File | Purpose |
|---|---|
| `conftest.py` | Toy corpus and fake models, so the tests need no downloads |
| `test_text_and_bm25.py` | Turkish lowercasing, normalisers, BM25 scoring |
| `test_fusion_and_disagreement.py` | RRF, RBO, the disagreement pool and gate modes |
| `test_method.py` | Evidence weights (soft and thresholds), candidate terms, term scoring, MMR, feedback sources, the cross-encoder cache and the query split |
| `test_evaluation.py` | Metrics, robustness and significance tests |
| `test_systems.py` | Every configured system runs end to end; DGQE diagnostics, fields, replayed LLM texts and precomputed cross-encoder scores |

Run with `python -m pytest -q` (33 tests).

## `colab/` and `server/` — GPU jobs

| Path | Purpose |
|---|---|
| `colab/dgqe_gpu.ipynb` | Colab notebook: bge cross-encoder scores and query2doc / HyDE texts (Qwen2.5-7B) |
| `colab/dgqe_gpu_tr_regen.ipynb` | Colab notebook: Turkish texts again with Qwen2.5-14B-Instruct-AWQ |
| `colab/send_to_friend/dgqe_rerank100.ipynb` | Notebook for the top-100 reranking scores |
| `server/fiqa/` | `run.sh`, `run_gpu.py`, `README.txt`: FiQA embeddings, cross-encoder scores and LLM texts on a GPU server |
| `server/llm_fb/` | `run.sh`, `run_llm.py`, `README.txt`: CSQE and LLM-PRF texts with vLLM |
| `colab/outputs/` | Stored outputs of these jobs (scores, generated texts, `meta.json` with settings and timings); they let all tables be recomputed without a GPU |

## `report/`

| File | Purpose |
|---|---|
| `final_report.tex`, `final_report.pdf` | The 8-page final report (ACM sigconf) |
| `references.bib` | Bibliography |
| `figures/make_final_figures.py` | Makes the figures of the final report from the runs |
| `figures/make_results_table.py` | Makes `figures/results_table.tex` (Table 4) with all significance marks |
| `figures/*.pdf` | Figures used by the report |

## `progress/`

One README per project step, written while the work was done: the plan and hypotheses
before each test, the config hashes, the results and the decisions.

| Step | Content |
|---|---|
| `step1_expansion_nfcorpus` | First expansion study on English NFCorpus (dev and test) |
| `step2_two_source_heldout` | Held-out split and feedback sources |
| `step3_turkish_nfcorpus` | DGQE on Turkish; morphology study (`tune_study.py`) |
| `step4_gpu_colab` | bge cross-encoder, query2doc and HyDE on Colab; 14B check |
| `step5_final_report` | Bug fixes and the first full report |
| `step6_rerank_baseline` | Expansion vs. reranking with the same cross-encoder |
| `step7_fiqa` | Second domain (FiQA) |
| `step8_llm_feedback` | LLM baselines that read retrieved documents (CSQE, LLM-PRF) |
| `step9_report_update` | Report update with steps 6–8 |
| `step10_final_report` | 8-page final report and its review rounds |
| `step11_presentation` | Final presentation |

## Generated folders (not in the repository)

| Folder | Content |
|---|---|
| `data/` | Collections, created by the data scripts |
| `cache/` | Embeddings, cross-encoder scores and Zeyrek analyses |
| `runs/` | Outputs of `run_experiment.py`, one folder per config |
