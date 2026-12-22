# DGQE: Dense-Guided Query Expansion for Turkish Retrieval

**CS533 Information Retrieval Systems, Bilkent University, Fall 2026, Group 1**
Nima Bagherzadeh Sanktarash, Mohammad Hosein Pour, Ahmet Furkan Kızıl, Mohammadshayan Shabani

DGQE is a query expansion method for BM25. It takes the top-10 passages of a dense
retriever, lets a multilingual cross-encoder give each passage a soft weight, and adds to
the query the terms that are frequent in the highly weighted passages but rare in the
collection. It needs no additional training and no large language model (LLM), and it uses
the same settings for Turkish and English and for two domains.

The final report is [`report/final_report.pdf`](report/final_report.pdf) (8 pages, ACM format;
source [`report/final_report.tex`](report/final_report.tex)). A file-by-file description of the
code is in [`CODE_STRUCTURE.md`](CODE_STRUCTURE.md).

> **About the name.** In the proposal, DGQE stood for *Disagreement*-Guided Query Expansion:
> feedback came only from passages on which BM25 and the dense retriever disagree. Our
> experiments showed that the judged dense top-10 works better, so the final method is
> *Dense*-Guided and keeps the acronym. The disagreement variants are still in the code as
> ablations (report, Sections 5.5 and 5.6).

---

## Contents

1. [Method](#1-method)
2. [Main results](#2-main-results)
3. [Installation](#3-installation)
4. [Data](#4-data)
5. [Running experiments](#5-running-experiments)
6. [Reproducing the report](#6-reproducing-the-report)
7. [GPU parts](#7-gpu-parts)
8. [Repository layout](#8-repository-layout)
9. [Evaluation protocol](#9-evaluation-protocol)

---

## 1. Method

For a query *q* (Algorithm 1 in the report; code: [`src/dgqe/method/pipeline.py`](src/dgqe/method/pipeline.py)):

1. **First rankings.** Dense retrieval (multilingual E5-base) gives *D*; BM25 over the lexical
   fields gives *L*.
2. **Feedback passages.** *C* = the top-*k* (*k* = 10) passages of *D*.
3. **Soft weights.** A cross-encoder scores every (query, passage) pair, and a softmax with
   temperature *T* = 3 over the raw logits turns the scores into passage weights *w_d*.
4. **Term scores.** For each candidate term (in at least two passages; no query terms,
   stopwords or numbers):
   `S(t) = p_C^w(t) · log⁺(p_C^w(t) / p_coll(t))`, where `p_C^w(t) = Σ_d w_d · tf(t,d)/|d|`
   and `p_coll` is the collection probability.
5. **Term selection.** MMR (μ = 0.7) picks *n_T* = 20 terms and avoids near-duplicates
   (co-occurrence and character-trigram similarity).
6. **Search.** `q' = (1 − α) q + α E` with α = 0.5 (each part normalised to sum to one) is run
   with BM25 on every lexical field over the full index; the field runs are fused with RRF.
7. **Optional fusion.** *DGQE + dense* fuses the result with the dense ranking *D*.

Turkish uses two lexical fields: the first five letters of each word (F5) and the Zeyrek
dictionary root. English uses one Snowball field. Only the analyzer and the stopword list
depend on the language.

## 2. Main results

nDCG@10 on the four test sets (DGQE with the mMiniLM cross-encoder; the full table with
Recall@100 and significance marks is Table 4 of the report):

| System | NFCorpus TR | NFCorpus EN | FiQA TR | FiQA EN |
|---|---:|---:|---:|---:|
| BM25 | 0.262 | 0.327 | 0.176 | 0.249 |
| Dense (mE5-base) | 0.238 | 0.324 | 0.223 | 0.393 |
| Hybrid (RRF) | 0.285 | 0.353 | 0.241 | 0.377 |
| RM3 | 0.274 | 0.345 | 0.162 | 0.229 |
| Dense PRF (no cross-encoder) | 0.287 | 0.361 | 0.206 | 0.312 |
| query2doc / HyDE (Qwen2.5-7B) | 0.260 / 0.249 | 0.352 / 0.340 | 0.183 / 0.219 | 0.262 / 0.373 |
| CSQE (Qwen2.5-7B) | 0.281 | 0.368 | 0.172 | 0.262 |
| **DGQE** | **0.297** | 0.367 | 0.227 | 0.340 |
| **DGQE + dense** | 0.280 | 0.361 | **0.257** | **0.410** |

- On 1,524 held-out Turkish NFCorpus queries, DGQE is significantly better than RM3, dense PRF,
  hybrid retrieval and all six LLM-based baselines (two-sided paired randomization tests,
  Holm-corrected).
- On English NFCorpus, the differences to the best LLM baselines that read retrieved
  documents are not significant.
- On FiQA, where the dense retriever is much stronger than BM25, DGQE is the best BM25
  expansion that we tested, and DGQE + dense beats hybrid retrieval in both languages.
- The cross-encoder scores only ten passages per query (about 4 ms on a GPU), while the four
  document-reading LLM baselines need 1.8 s per query in Turkish for generation.

## 3. Installation

Python 3.10–3.12 (tested with 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # includes matplotlib (figures) and pytest
pip install -e .
python -m pytest -q                  # 33 tests, a few seconds, no downloads
```

On a CUDA machine, install the matching PyTorch build first
(e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`). The device is
chosen automatically: CUDA, then Apple MPS, then CPU. The report is built with
[Tectonic](https://tectonic-typesetting.github.io): `cd report && tectonic final_report.tex`.

## 4. Data

Collections are stored under `data/<name>/` in BEIR format and are not part of the
repository. The scripts download and convert them:

```bash
python scripts/download_beir.py nfcorpus
python scripts/split_queries.py data/nfcorpus --tune 500          # tune / held-out split
python scripts/prepare_hf_beir.py selmanbaysan/nfcorpus-tr --name nfcorpus-tr
cp data/nfcorpus/qrels/{tune,heldout}.tsv data/nfcorpus-tr/qrels/

python scripts/download_beir.py fiqa
python scripts/prepare_hf_beir.py selmanbaysan/fiqa-tr --name fiqa-tr
```

| Collection | Domain | Documents | Test queries | Relevant / query |
|---|---|---:|---:|---:|
| NFCorpus / NFCorpus-TR | health | 3,633 | 1,524 (held-out) | 53.1 |
| FiQA / FiQA-TR | finance | 57,638 | 648 (BEIR test) | 2.6 |

The Turkish versions are machine translations with the same ids and judgments, so every
Turkish result has an exact English counterpart. NFCorpus-TR titles were not translated,
so titles are dropped in both languages. The NFCorpus evaluation set is built from the
training split: queries that duplicate a dev or test query are removed, near-duplicates
(same normalised text, or a Jaccard overlap of at least 0.8 of the relevant documents) are
reduced to one query, and the remaining queries are split into 500 tuning and 1,524
held-out queries (seed 13). SciFact, SciFact-TR and RAGTurk were used in an earlier phase
(`scripts/prepare_hf_beir.py`, `scripts/prepare_ragturk.py`).

## 5. Running experiments

Every experiment is one YAML file in [`configs/`](configs):

```bash
python scripts/run_experiment.py configs/nfcorpus_tr_heldout.yaml
python scripts/run_experiment.py configs/nfcorpus_tr_heldout.yaml --only bm25 rm3 dgqe_soft
python scripts/run_experiment.py configs/nfcorpus_tr_heldout.yaml --max-queries 50
```

A config defines the dataset and split, the lexical fields, the dense model, the
cross-encoder and the list of systems with their settings. The final DGQE system is:

```yaml
- name: dgqe_soft
  type: dgqe
  pool: {source: dense_topk, max_size: 10}
  evidence: {mode: soft, temperature: 3.0}
  terms: {lam: 0.0}
  selection: {n_terms: 20, mu: 0.7}
  alpha: 0.5
  output: lexical          # "hybrid" gives DGQE + dense
```

Outputs are written to `runs/<experiment>/`:

| File | Content |
|---|---|
| `results.md`, `results.json` | mean metrics per system, robustness index, win/tie/loss and Holm-corrected p-values against the reference systems |
| `per_query.json` | per-query nDCG@10, Recall@k, MRR@10 and MAP for every system |
| `diagnostics/<system>.jsonl` | per query: passage weights, expansion terms, pool sizes, cross-encoder pairs |
| `runs/<system>.trec` | TREC run files (re-scored with `scripts/evaluate_runs.py`) |

Embeddings, cross-encoder scores and Zeyrek analyses are cached in `cache/`, so a second run
of a config is fast.

## 6. Reproducing the report

| Report element | Configs / scripts |
|---|---|
| Table 4, NFCorpus (Turkish / English) | `nfcorpus_tr_heldout.yaml`, `nfcorpus_heldout_notitle.yaml` |
| Table 4, bge cross-encoder, query2doc, HyDE | `nfcorpus_tr_gpu_heldout.yaml`, `nfcorpus_notitle_gpu_heldout.yaml` |
| Table 4, Q2D/PRF, CoT/PRF, CSQE | `nfcorpus_tr_heldout_llmfb.yaml`, `nfcorpus_heldout_notitle_llmfb.yaml` (and `*_clean.yaml` for the clean-text check) |
| Table 4, FiQA | `fiqa_{tr,en}_test.yaml`, `fiqa_{tr,en}_test_bge.yaml`, `fiqa_{tr,en}_test_llm.yaml`, `fiqa_{tr,en}_test_llmfb.yaml` |
| Table 4, reranking rows | `scripts/rerank_study.py` (uses the saved runs and judge scores) |
| Table 4 file | `PYTHONPATH=src python report/figures/make_results_table.py` |
| Table 3, planned comparisons across runs | `scripts/compare_runs.py` |
| Table 6, design choices | `nfcorpus_dev_expansion.yaml` (dev), `nfcorpus_test_expansion.yaml` (test), `nfcorpus_heldout_two_source.yaml` (held-out) |
| Parameter study (Figure 5) | `nfcorpus_dev_expansion.yaml`, `nfcorpus_{tr,notitle}_gpu_tune.yaml` |
| Morphology (Figure 7, Section 5.7) | `progress/step3_turkish_nfcorpus/tune_study.py` with `nfcorpus_tr_tune.yaml` (Figure 7); `nfcorpus_tr_heldout_surface.yaml`, `nfcorpus_tr_heldout_rootpos.yaml` (held-out) |
| 14B check (Section 5.2) | `nfcorpus_tr_gpu14b_heldout.yaml` |
| All figures | `python report/figures/make_final_figures.py` (Figure 2 also needs the TREC run files in `runs/*/runs/`, which a run of the two held-out configs writes) |

Settings were selected on the English NFCorpus dev queries (plus the lexical fields on the
Turkish tune queries and the bge temperature on the tune queries) and then frozen. Every
test config was written, hashed and run once; the plans, hashes and results of each step are
in [`progress/`](progress).

## 7. GPU parts

Some inputs were computed on a GPU (Google Colab and a server with an RTX PRO 6000):
the bge-reranker scores, the reranking scores of the top-100, the FiQA embeddings and all
LLM texts (Qwen2.5-7B-Instruct with vLLM; Qwen2.5-14B-Instruct-AWQ for the Turkish check).

| Job | Export inputs | Run | Import outputs |
|---|---|---|---|
| bge scores, query2doc / HyDE texts | `scripts/export_colab_inputs.py` | `colab/dgqe_gpu.ipynb` (`colab/dgqe_gpu_tr_regen.ipynb` for 14B) | `scripts/import_colab_outputs.py colab/outputs` |
| Reranking top-100 | `scripts/export_rerank_inputs.py` | `colab/send_to_friend/dgqe_rerank100.ipynb` | read by `scripts/rerank_study.py` |
| FiQA embeddings, scores, texts | `scripts/export_fiqa_inputs.py` | `server/fiqa/run.sh` | `scripts/import_fiqa_outputs.py colab/outputs/fiqa` |
| CSQE, Q2D/PRF, CoT/PRF texts | `scripts/export_llm_feedback_inputs.py` | `server/llm_fb/run.sh` | read from `colab/outputs/llm_fb/` |

The returned outputs are stored in `colab/outputs/`, so all tables can be recomputed on a
laptop without a GPU. Configs with `precomputed: true` read the stored cross-encoder scores
and never load the large model.

## 8. Repository layout

```
src/dgqe/        Python package: text analysis, retrieval, feedback, the method, baselines, evaluation
configs/         one YAML file per experiment
scripts/         data preparation, experiment runner, analyses, GPU export/import
tests/           unit and end-to-end tests with toy data and fake models
colab/, server/  GPU notebooks and server jobs, and their stored outputs (colab/outputs/)
report/          final report (LaTeX, PDF), figures and the scripts that make them
progress/        one README per project step: plan, config hashes, results
```

See [`CODE_STRUCTURE.md`](CODE_STRUCTURE.md) for every file.

## 9. Evaluation protocol

- **Metrics:** nDCG@10 (main), Recall@100, MAP, MRR@10.
- **Significance:** two-sided paired randomization test (10⁴ permutations, seed 13) with Holm
  correction over the planned family or over the systems of a table column.
- **Robustness:** robustness index and win/tie/loss counts against each reference system.
- **Cost:** cross-encoder pairs per query and model inference time.
