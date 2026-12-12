# DGQE: Disagreement-Guided Query Expansion for Turkish Retrieval

Term project for CS533 Information Retrieval Systems (Bilkent University, Fall 2026).

DGQE expands a BM25 query using passages that a **dense retriever ranks high
but BM25 misses** (the *disagreement pool*). A cross-encoder partitions these
passages into credible evidence **P** and distractors **N**. Candidate terms are
scored *contrastively* (P against N and the collection), and the expanded
lexical run is fused with the dense run. A query-level disagreement score
(1 − RBO between the two rankings) gates how strongly each query is expanded.

The method, all experiments and results so far, and the open problems are described in
[report/main.pdf](report/main.pdf) (source: [report/main.tex](report/main.tex),
[report/references.bib](report/references.bib)).

**Status.**
- **Implemented:** the full DGQE pipeline, the baselines and ablations, the evaluation protocol, Turkish morphological normalisation (Zeyrek, Snowball and F5), and data preparation for RAGTurk and SciFact-TR.
- **Not yet implemented:** a diffusion-LM candidate generator. An interface is provided; see [Extension points](#10-extension-points).

---

## 1. Installation

Python 3.10–3.12 is required; PyTorch does not yet support newer versions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On a CUDA machine, install the matching PyTorch build first, then run the
commands above. For example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

The device is chosen automatically: CUDA if available, then Apple MPS, then CPU.

To check the installation (23 tests, a few seconds, no downloads):

```bash
python -m pytest -q
```

---

## 2. Data

Datasets are stored under `data/<name>/` in BEIR format. They are not part of
the repository; the scripts below download and convert them.

```bash
python scripts/download_beir.py scifact                                     # English SciFact
```

```bash
python scripts/prepare_hf_beir.py selmanbaysan/scifact-tr --name scifact-tr  # Turkish SciFact
```

```bash
python scripts/prepare_ragturk.py                                           # RAGTurk (Wikipedia part)
```

| dataset | documents | queries | notes |
|---|---|---|---|
| SciFact | 5,183 | 300 test | English reference collection |
| SciFact-TR | 5,183 | 300 test (train split used as dev) | Turkish translation of SciFact with identical qrels, which allows a parallel English/Turkish comparison. Titles are untranslated, so `use_title: false`. |
| RAGTurk (Wikipedia) | 24,103 chunks from 2,790 articles | 1,674 dev / 3,905 test | qrels from `related_chunk_ids`; the dev/test split is grouped by article; FACTUAL / INTERPRETATION labels are kept in `queries.jsonl` |

The RAGTurk web-news subset is distributed only as markdown and is not
converted.

Any other BEIR-format collection can be added by placing the following files
under `data/<name>/`:

```
corpus.jsonl     {"_id": "...", "title": "...", "text": "..."}
queries.jsonl    {"_id": "...", "text": "..."}
qrels/test.tsv   query-id<TAB>corpus-id<TAB>score   (with a header line)
qrels/dev.tsv    optional, used for tuning
```

Turkish BEIR-style collections on Hugging Face (e.g. fiqa-tr, nfcorpus-tr) can
be fetched with `scripts/prepare_hf_beir.py`.

---

## 3. Running experiments

Every experiment is defined by a YAML file in `configs/`.

```bash
python scripts/run_experiment.py configs/scifact_tr_smoke.yaml     # 30 queries, small models
```

```bash
python scripts/oracle_analysis.py configs/scifact_tr_smoke.yaml    # which retriever finds the relevant documents
```

Options for `run_experiment.py`:
- `--only dgqe hybrid_rrf` runs a subset of systems.
- `--max-queries N` limits the number of queries.
- `--with-llm` also runs the HyDE and query2doc baselines, which require a generator model.

| config | purpose |
|---|---|
| `scifact_smoke.yaml` | reference list of all systems (baselines, DGQE, ablations); English SciFact, 30 queries |
| `scifact_tr_smoke.yaml`, `ragturk_smoke.yaml` | Turkish, 30 queries, plus the morphology comparison systems |
| `scifact_full.yaml`, `scifact_tr_full.yaml`, `ragturk_full.yaml` | full test sets with `multilingual-e5-base` |
| `scifact_notitle.yaml` | English SciFact without titles, matched to SciFact-TR (run with `--only bm25_surface bm25_prefix5 dense hybrid_rrf`) |
| `scifact_tr_dev_fields.yaml` | SciFact-TR development split (train qrels): which lexical fields to fuse into L |
| `scifact_tr_dev_dgqe.yaml`, `scifact_tr_dev_dgqe2.yaml` | SciFact-TR development split: DGQE judge, pool and weight settings |
| `scifact_tr_tuned.yaml` | SciFact-TR test run with the settings chosen on the development split; Holm correction over planned comparisons (`holm_family`) |
| `scifact_tr_judge_ablation.yaml` | SciFact-TR test: judge filtering with and without negative evidence |
| `turkish_template.yaml` | starting point for a new Turkish collection |

Other configs reuse the system list through `systems_from:` and add systems
through `extra_systems:`.

Outputs are written to `runs/<experiment>/`:

| file | content |
|---|---|
| `results.md`, `results.json` | mean metrics per system; Robustness Index, win/tie/loss and Holm-corrected p-values against each reference system |
| `per_query.json` | per-query metric values |
| `runs/<system>.trec` | TREC run files (re-scored with `scripts/evaluate_runs.py`) |
| `diagnostics/<system>.jsonl` | per query: disagreement, gate value, pool/P/N sizes, expansion terms, cross-encoder pairs |
| `oracle_analysis.json` | output of the oracle analysis |

`scripts/export_latex_table.py` converts `results.json` into LaTeX table rows.

---

## 4. Repository structure

```
configs/                 experiment definitions (dataset, models, systems)
scripts/
  download_beir.py       BEIR download (UKP server, Hugging Face fallback)
  prepare_ragturk.py     RAGTurk -> BEIR format, article-grouped dev/test split
  prepare_hf_beir.py     Hugging Face BEIR-style repository -> data/<name>
  run_experiment.py      runs systems; writes runs, metrics and significance tests
  oracle_analysis.py     lexical-only / dense-only / both / neither analysis
  evaluate_runs.py       re-scores saved .trec runs
  export_latex_table.py  results.json -> LaTeX table rows
src/dgqe/
  data/loaders.py        BEIR-format loader
  text/
    tokenize.py          Turkish-aware lowercasing (I->ı, İ->i), apostrophe-suffix handling
    stopwords.py         English and Turkish stopword lists
    normalizers.py       surface, prefix-n (F5), character n-grams, generic lemma hook
    morphology.py        Zeyrek (stem / root) and Snowball normalisers with on-disk cache
  retrieval/
    bm25.py              sparse-matrix BM25 with weighted queries
    dense.py             bi-encoder, exact search, embedding cache
    fusion.py            RRF, CombSUM
    rerank.py            cross-encoder scorer (counts scored pairs)
  feedback/
    term_stats.py        feedback language models, query interpolation
    rm3.py               RM3
    rocchio.py           Rocchio in embedding space
  method/                the proposed method
    disagreement.py      RBO, disagreement pools, gate
    evidence.py          cross-encoder P / N / U partition
    term_scoring.py      candidate filtering; proposal Eq. (1) and contrastive scorers
    selection.py         MMR term selection
    pipeline.py          DGQE end to end (Algorithm 1 in the report)
  baselines/registry.py  all comparison systems, built from config entries
  evaluation/
    metrics.py           nDCG@k, MRR@k, Recall@k, P@k, MAP
    robustness.py        Robustness Index, win/tie/loss
    significance.py      paired randomization test, Holm correction
  generation/
    base.py              Generator protocol, prompts (EN/TR), keyword provider
    hf_causal.py         autoregressive Hugging Face generator (HyDE, query2doc)
    diffusion.py         diffusion-LM generator interface (not implemented)
  context.py             SearchContext: shared indexes, models and per-query caches
  experiment.py          config -> context -> systems -> evaluation -> output files
  analysis.py            oracle analysis
tests/                   unit and end-to-end tests with mock models
report/                  project report (main.tex, compiled with `tectonic main.tex`) and its figures
```

---

## 5. Method

For each query (`src/dgqe/method/pipeline.py`):

1. **First stage.**
   - BM25 runs on each fused lexical field (by default surface forms and Zeyrek stems), and RRF combines the field runs into the lexical ranking **L**.
   - A multilingual bi-encoder produces the dense ranking **D**.
   - The hybrid ranking is **H = RRF(L, D)**.
2. **Gate.** The disagreement δ = 1 − RBO(L, D) sets the expansion strength g. Modes:
   - `none`: always expand;
   - `threshold`: expand only if δ ≥ τ;
   - `adaptive`: g = min(1, δ/τ).

   Setting `invert: true` reverses the direction.
3. **Disagreement pool.** The pool contains documents in the dense top-*m* whose lexical rank is at least Δ positions lower, or that BM25 did not retrieve. It holds at most `max_size` documents.
4. **Evidence partition.** The cross-encoder scores only the pool and assigns each document to **P**, **N** or unused. Two threshold modes are available:
   - `absolute`: thresholds on the sigmoid probability;
   - `anchor`: thresholds relative to the top hybrid document's score.

   If P is empty, the query is not expanded.
5. **Term scoring.**
   - `proposal`: Eq. (1) of the proposal (IDF-weighted Rocchio).
   - `contrastive` (default): `p_P log⁺(p_P/p_C) − λ p_N log⁺(p_N/p_C)`.
6. **Selection.** MMR selects the expansion terms. Term similarity combines co-occurrence with character-trigram Jaccard.
7. **Reformulation.** The expanded query `q' = (1 − αg)·q + αg·e` is run on each field's full index, and the field runs are fused into **L'**.
8. **Bidirectional variant (optional).** The mirror pool (high lexical rank, low dense rank) updates the dense query vector by Rocchio, giving **D'**.
9. **Output.** The final ranking is `RRF(L', D)`, `RRF(L', D')` or `L'` alone.

## 6. Baselines and ablations

| config `type` | system |
|---|---|
| `bm25` | BM25 on one field (surface, prefix5, Snowball, Zeyrek stem/root) |
| `lexical_rrf` | RRF over lexical fields |
| `rm3` | RM3 per field; `hybrid: true` fuses it with the dense run |
| `dense` | multilingual-E5 bi-encoder |
| `dense_rocchio` | dense pseudo-relevance feedback (Rocchio on the top-k) |
| `hybrid_rrf` | RRF(lexical, dense): the main reference system |
| `ce_rerank` | cross-encoder reranking of the hybrid top-100 |
| `query2doc` | query repeated ×5 plus an LLM pseudo-document, searched with BM25 |
| `hyde` | mean embedding of the query and an LLM pseudo-document |
| `dgqe` with `pool.source: dense_topk`, `evidence.judge: none`, `terms.lam: 0` (named `dense_prf_bm25` in the configs) | dense-feedback expansion of BM25 without disagreement or negative evidence (CeQE-style) |

Ablations:
- `dgqe_lexical_only`: no dense fusion at the output.
- `dgqe_eq1`: the proposal's Eq. (1) scorer instead of the contrastive scorer.
- `dgqe_pool_dense_topk`: dense top-k pool instead of the disagreement pool.
- `dgqe_anchor`: anchor-relative thresholds.
- `dgqe_gated`: disagreement gate.
- `dgqe_bidir`: bidirectional variant.

All `DGQEConfig` parameters can be set per system in YAML.

## 7. Evaluation

- **Metrics:** nDCG@10, MRR@10, Recall@k and MAP.
- **Robustness:** the Robustness Index and win/tie/loss counts against each reference system.
- **Significance:** a paired randomization test with 10⁴ permutations and Holm correction across systems.
- **Cost:** cross-encoder pairs per query and milliseconds per query on top of the shared first stage.

## 8. Turkish morphology

| field `kind` | normalisation | *kitaplarımızdan* / *gözlükçüler* |
|---|---|---|
| `surface` | lowercased word form | kitaplarımızdan / gözlükçüler |
| `prefix` (n = 5) | F5 truncation (Can et al., 2008) | kitap / gözlü |
| `snowball` | Snowball Turkish stemmer | kitap / gözlükçü |
| `zeyrek`, `mode: stem` | Zeyrek analysis; inflection removed, derivation kept | kitap / gözlükçü |
| `zeyrek`, `mode: root` | Zeyrek dictionary root | kitap / göz |

- **Ambiguity.** Zeyrek analyses each word without context. Ambiguous analyses are resolved by rule: keep the word if it is itself a candidate, otherwise take the majority candidate, otherwise the shorter one.
- **Cache.** Analyses are cached in `cache/morph_<name>.json`.
- **Apostrophes.** For Turkish, the suffix after an apostrophe is removed (*İstanbul'da* → *istanbul*).
- **Fused and comparison-only fields.** Fields marked `fuse: false` are indexed only for the morphology comparison. The lexical ranking used by all systems fuses the remaining fields.

## 9. Computational cost

Throughput measured on an Apple M1 Pro (MPS):

| component | throughput |
|---|---|
| `multilingual-e5-base` embedding | 90 passages/s |
| `multilingual-e5-large` embedding | 26 passages/s |
| `mmarco-mMiniLMv2` cross-encoder | 141 pairs/s |
| `bge-reranker-v2-m3` cross-encoder | 16 pairs/s |
| first-stage retrieval | 15–30 ms/query |

Peak memory is about 2 GB. Estimated time for a full run on that machine:

| run | time on M1 Pro |
|---|---|
| SciFact or SciFact-TR, full test set | 6–7 min each (measured) |
| RAGTurk test (3,905 queries), e5-base + mMiniLM | ≈ 1.3 h |
| RAGTurk test with `bge-reranker-v2-m3` | ≈ 8 h; a CUDA GPU is recommended |
| `--with-llm` (Qwen2.5-0.5B) | ≈ +2 h; 7B generators require a GPU |

The cross-encoder reranking baseline dominates the cost. Setting `depth: 50`
for `ce_rerank` halves it.

## 10. Extension points

- **Morphological analysers.** Wrap the analyser in `LemmaNormalizer` (`src/dgqe/text/normalizers.py`), or add a class to `src/dgqe/text/morphology.py` and register its `kind` in `build_analyzer`. All systems, including DGQE's per-field expansion, then use it as a lexical field.
- **Diffusion LM.** Implement `generate()` in `src/dgqe/generation/diffusion.py`, which follows the `Generator` protocol. The generator can then be used in two ways:
  - as the HyDE / query2doc generator;
  - as a DGQE term proposer: `DGQE(ctx, cfg, candidate_provider=keyword_provider(gen, "tr"))`. Proposed terms enter the same contrastive scorer and must occur in P.
