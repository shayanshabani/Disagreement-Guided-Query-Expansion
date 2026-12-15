# Step 4: GPU work on Colab (LLM expansion baselines, stronger judge)

15 December 2026. Status: **code ready, waiting for the Colab run.**

## Why

- Reviewers will ask how DGQE compares with **LLM-based expansion**. The two standard
  ones are query2doc (Wang et al. 2023: BM25 with the query repeated 5 times plus
  one LLM-written passage) and HyDE (Gao et al. 2023: dense retrieval with the mean
  embedding of the query and 8 LLM-written passages). Both need a 7B LLM, which is too
  slow on the laptop.
- Step 3 showed that the judge matters more in Turkish. A stronger multilingual judge
  (**bge-reranker-v2-m3**, about 8x slower than mMiniLM) may help more.

## What runs where

Only model outputs are computed on Colab; retrieval and evaluation stay on the laptop.

| where | what |
|---|---|
| laptop | `scripts/export_colab_inputs.py`: prompts + judge pools (dense top-10) -> `colab/dgqe_inputs.zip` (3.6 MB, already made) |
| Colab | `colab/dgqe_gpu.ipynb`: A) bge-reranker scores for 40,480 pairs, B) 8 pseudo-documents for 4,022 prompts with Qwen2.5-7B-Instruct |
| laptop | `scripts/import_colab_outputs.py`: scores -> judge cache; checks that the Colab texts were the local texts |
| laptop | tune and held-out runs with `cross_encoder: {precomputed: true}` and `generator: {file: ...}` |

Sets: NFCorpus-TR and English NFCorpus without titles, 500 tune + 1,524 held-out
queries each (the step 2-3 split).

## What to do on Colab (once)

1. In Google Drive make the folder **`MyDrive/dgqe_colab`** and upload
   **`colab/dgqe_inputs.zip`** into it.
2. Open colab.research.google.com -> *File -> Upload notebook* -> **`colab/dgqe_gpu.ipynb`**.
3. *Runtime -> Change runtime type -> **A100*** (L4 is fine too; T4 is too small,
   then set `LLM = "Qwen/Qwen2.5-3B-Instruct"` in part B).
4. *Runtime -> **Run all***. Allow the Drive access when asked.
   - If the vLLM install asks to restart the session: restart, then *Run all* again.
     Finished parts are skipped.
   - If vLLM fails to install, set `USE_VLLM = False` in part B and run again.
5. The last cell prints a few examples and counts. When it says "Now download",
   download the **three files** in `MyDrive/dgqe_colab/outputs/`
   (`rerank_scores.jsonl`, `pseudo_docs.jsonl`, `meta.json`, together ~15 MB) and put
   them in **`colab/outputs/`** of the repo. Then tell Claude.

Expected time on an A100: about 20-30 minutes in total.

## What happens after (laptop)

1. `python scripts/import_colab_outputs.py colab/outputs` (must print `OK` for the
   sanity check).
2. Tune runs (`configs/nfcorpus_tr_gpu_tune.yaml`, `configs/nfcorpus_notitle_gpu_tune.yaml`):
   choose only the bge temperature; HyDE and query2doc keep their published settings.
3. Held-out configs are written with the chosen temperature and the hypotheses below,
   hashed, then run once.

Planned questions for held-out:

- G1: DGQE (BM25 output) vs query2doc (BM25 output), both languages. Open question,
  two-sided test.
- G2: DGQE with bge-reranker vs DGQE with mMiniLM (step 3 run, same queries).
- G3: DGQE vs HyDE (dense output).
- Cost: LLM generation time per query vs judge pairs per query, from `meta.json`.

## Code changes

- `src/dgqe/generation/file_generator.py`: replays pseudo-documents from a file;
  asking for a prompt n times gives its first n stored samples.
- `src/dgqe/retrieval/rerank.py`: `PrecomputedScorer` reads judge scores only from
  the cache and fails loudly on a missing pair (no silent CPU run of a large model).
- `src/dgqe/experiment.py`: `generator.file` and `cross_encoder.precomputed`.
- `tests/test_systems.py`: two tests (33 pass). A 5-query dry run with fake Colab
  outputs ran the whole tune config (HyDE, query2doc, DGQE with precomputed judge).

## First Colab run (15 December 2026): checks

- L4 GPU. bge-reranker: 20,240 pairs per language in 178 s (~0.09 s per query for
  10 pairs). Qwen2.5-7B with vLLM: 4,022 prompts x 8 texts in 2,637 s including
  ~4 min start-up (~0.6 s per query).
- Imported into the local caches. The mMiniLM sanity scores match the laptop's
  (corr 1.000, max difference 0.011 = fp16) in both languages: same texts.
- English pseudo-documents are fluent and on topic (~100 words).
- **Turkish pseudo-documents are weak**: 14.7% drift into Chinese (7.3% mostly
  Chinese), only ~49 words (Turkish needs more tokens per word, 128 tokens),
  and often factually wrong (e.g. "narenciye", citrus, described as a flower family).

That is a finding in itself (a 7B open LLM is a poor source of Turkish expansion
text), but it could make the LLM baselines look set up to lose. So the first run
stays the planned setting, and a **robustness check** regenerates the Turkish
prompts with `colab/dgqe_gpu_tr_regen.ipynb`: Qwen2.5-14B-Instruct-AWQ, a
"write only in Turkish" system message, 256 new tokens (about 100 words), and
10 samples of which the first 8 without CJK characters are kept. Its output
(`pseudo_docs_tr_qwen14b.jsonl`) goes to `colab/outputs/`; the user prompts are
the same, so only `generator.file` changes in the config.

## Tune (500 queries, nDCG@10)

| system | NFCorpus-TR | EN no titles |
|---|---|---|
| BM25 | .273 | .344 |
| dense | .243 | .332 |
| RM3 | .284 | .363 |
| query2doc (Qwen2.5-7B) | .269 | .358 |
| HyDE (Qwen2.5-7B) | .249 | .348 |
| DGQE, bge judge, T = 0.5 / 1 / 2 / 3 / 5 | .320 / .321 / .320 / **.322** / .318 | .374 / .382 / .386 / **.387** / .386 |
| DGQE, mMiniLM judge (step 3) | .316 | - |

T = 3 fixed for both languages (also the mMiniLM value), then the held-out configs
were hashed: `nfcorpus_tr_gpu_heldout.yaml` d6434f47..., `nfcorpus_notitle_gpu_heldout.yaml`
f6a431dd... (`sha256sum` checked OK after the run).

## Held-out (1,524 queries, run once)

Runs: `runs/nfcorpus_tr_gpu_heldout/`, `runs/nfcorpus_notitle_gpu_heldout/`.
DGQE-mMiniLM and dense PRF come from the step 3 / step 2 held-out runs (same queries).

| system | TR nDCG@10 | TR R@100 | TR MAP | EN nDCG@10 | EN R@100 | EN MAP |
|---|---|---|---|---|---|---|
| BM25 | .262 | .219 | .099 | .327 | .231 | .125 |
| dense | .238 | .203 | .091 | .325 | .269 | .137 |
| hybrid RRF | .285 | .243 | .117 | .353 | .289 | .154 |
| RM3 | .274 | .250 | .117 | .345 | .277 | .149 |
| query2doc (7B) | .260 | .236 | .107 | .352 | .283 | .151 |
| HyDE (7B) | .249 | .235 | .102 | .341 | **.308** | .153 |
| DGQE, mMiniLM | .297 | .262 | .128 | .367 | .300 | .163 |
| DGQE, bge | **.304** | **.267** | **.132** | **.372** | .301 | **.165** |

Planned questions (`scripts/compare_runs.py`, paired randomization, Holm over G1-G3
per metric):

| | TR nDCG@10 | TR R@100 | EN nDCG@10 | EN R@100 |
|---|---|---|---|---|
| G1 DGQE-mMiniLM - query2doc | +.037 (p_H .0003) | +.027 (.0003) | +.015 (.0003) | +.017 (.0003) |
| G2 DGQE-bge - DGQE-mMiniLM | +.007 (.0003) | +.004 (.005) | +.006 (.0025) | +.001 (.51) |
| G3 DGQE-mMiniLM - HyDE | +.048 (.0003) | +.027 (.0003) | +.026 (.0003) | -.008 (.13) |

- **G1 confirmed in both languages.** query2doc does nothing in Turkish (-.002 vs
  BM25, p .41) and helps in English (+.024 vs BM25) but stays below RM3's
  recall and below DGQE on every metric.
- **G2: a stronger judge helps a little.** +.006/+.007 nDCG@10, significant in both
  languages; recall@100 in English does not move. The method does not depend on a
  big judge: the 118M mMiniLM gets most of the gain.
- **G3 confirmed for precision.** HyDE is below BM25 in Turkish nDCG@10. In English
  HyDE has the best recall@100 (.308) and recall@1000 (.650); DGQE is not
  significantly different there (-.008, p_H .13). So LLM text helps deep recall in
  English, not the top ranks.
- Turkish LLM numbers are with the weak 7B Turkish texts (see the checks above).
  They stay the planned result; the 14B regeneration is a robustness check.

### Cost per query (L4 GPU, batched throughput)

| | work per query | time per query |
|---|---|---|
| DGQE judge (bge-reranker-v2-m3) | 10 query-passage pairs | ~0.09 s |
| LLM pseudo-docs (Qwen2.5-7B, vLLM) | 8 texts x 128 tokens | ~0.6 s (2,637 s / 4,022 prompts) |

On the laptop CPU, HyDE also has to embed 8 texts per query (1.2-1.6 s per query in
the run tables). DGQE needs no generator and is better on precision in both languages.

## Turkish regeneration with Qwen2.5-14B (robustness check)

Colab (`colab/dgqe_gpu_tr_regen.ipynb`, L4): 1,998 Turkish prompts x 10 samples in
2,967 s (~1.5 s per query). 78.5% of raw samples had no CJK; 705 prompts had fewer
than 8 clean samples and were padded with CJK-stripped samples.

| kept texts (8 per prompt) | 7B, first run | 14B, Turkish system message |
|---|---|---|
| with CJK characters | 14.7% | 0% |
| any non-Latin character | 17.8% | 4.3% (mostly stray Cyrillic letters inside Turkish words) |
| more than 30% non-Latin | 8.3% | 0.8% |
| prompts with all 8 texts clean | 25.7% | 72.1% |
| median words | 49 | 48 (the model stops by itself; 256 tokens is rarely reached) |
| under 10 words | 458 | 131 (stripped fragments) |

The texts are fluent Turkish, but facts are still often wrong ("narenciye" becomes a
lemon drink). Configs: `configs/nfcorpus_tr_gpu14b_tune.yaml` (reference only, nothing
tuned) and `configs/nfcorpus_tr_gpu14b_heldout.yaml` (R1-R4 in the header; sha256
7bfb4a85..., written and hashed before any 14B run).

### Results (held-out, 1,524 queries, run once; sha256 checked OK)

Tune (500, reference only): query2doc-14B .271 nDCG@10 (7B .269), HyDE-14B .254 (7B .249).

| system | nDCG@10 | R@100 | MAP |
|---|---|---|---|
| BM25 | .262 | .219 | .099 |
| RM3 | .274 | .250 | .117 |
| query2doc 7B / 14B | .260 / .258 | .236 / .242 | .107 / .106 |
| HyDE 7B / 14B | .249 / .247 | .235 / .234 | .102 / .100 |
| DGQE, mMiniLM | .297 | .262 | .128 |

Planned tests (Holm over R1-R4 per metric):

| | nDCG@10 | R@100 | MAP |
|---|---|---|---|
| R1 query2doc 14B - 7B | -.002 (p_H .90) | +.006 (.022) | -.000 (.74) |
| R2 HyDE 14B - 7B | -.002 (.90) | -.002 (.53) | -.002 (.11) |
| R3 DGQE - query2doc-14B | +.039 (.0004) | +.020 (.0004) | +.021 (.0004) |
| R4 DGQE - HyDE-14B | +.050 (.0004) | +.029 (.0004) | +.027 (.0004) |

- **Cleaner Turkish text does not help.** Removing the Chinese drift and using a 2x
  larger model changes nothing at the top ranks (only query2doc recall@100 +.006).
  The bottleneck is the content (hallucinated medical facts), not the script.
- **G1 and G3 are robust**: DGQE stays ahead of both LLM baselines by the same margins.
- Unplanned, for context: query2doc-14B is still not above BM25 (-.004, p .14) and is
  below RM3 (-.016, p .0001); HyDE-14B is above dense (+.009, p .011).
- Take-away for the report: for Turkish medical IR, an open 7-14B LLM is a worse
  expansion source than the collection itself judged by a small cross-encoder, and it
  costs ~0.6-1.5 s of GPU per query against ~0.09 s for the judge.
