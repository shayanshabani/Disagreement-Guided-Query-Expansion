# Step 8: LLM baselines that read the retrieved documents (CSQE, LLM-PRF)

18 December 2026. Written, with the config hashes below, before any output was generated.

## Why

The closest competitor to DGQE is an LLM that reads the same feedback documents and writes
the expansion itself. Two published forms:

- **CSQE**, Lei et al., EACL 2024 ("Corpus-Steered Query Expansion with Large Language
  Models"). The LLM marks the relevant documents among the BM25 top-10 and copies their key
  sentences; these are added to the query together with KEQE (query2doc-style) passages.
- **LLM-based PRF**, Jagerman et al. 2023 ("Query Expansion by Prompting Large Language
  Models"): Q2D/PRF and CoT/PRF prompts with the BM25 top-3 documents.

## Settings (frozen, from the papers and the CSQE authors' code)

| system | feedback | LLM calls per query | query text for BM25 |
|---|---|---|---|
| keqe | none | 2 passages, T=1.0 | query x2 + passages, lower-cased |
| csqe | BM25 top-10, 128 words each | keqe + 2 extractions, T=1.0, <=1024 tokens | query x2 + passages + quoted sentences |
| csqe_dense (NFCorpus) | DGQE's dense top-10 | as csqe | as csqe |
| q2d_prf | BM25 top-3, 128 words each | 1, greedy, <=256 tokens | query x5 + passage |
| cot_prf | BM25 top-3, 128 words each | 1, greedy, <=256 tokens | query x5 + rationale/answer |

- Prompts: `src/dgqe/generation/feedback_prompts.py`. English text verbatim from the CSQE code
  and the Jagerman et al. Table 3; Turkish versions are our translations (also of the CSQE
  one-shot example), as for the Turkish HyDE prompt.
- Differences from the papers, stated in the report: Qwen2.5-7B-Instruct instead of
  GPT-3.5 / Flan-UL2; our BM25 (Turkish F5 + Zeyrek root, English Snowball) instead of
  Pyserini; 128 words instead of 128 spaCy tokens; quoted sentences are also accepted in
  typographic quotes; greedy decoding for the PRF prompts (not stated in the paper); PRF
  documents also cut to 128 words.
- Sets: NFCorpus held-out (TR, EN; 1,524 queries) and FiQA test (TR, EN; 648 queries).
  csqe_dense only on NFCorpus (FiQA embeddings come from the first server job).

## Planned comparisons

nDCG@10 main, also Recall@100 and MAP; two-sided paired randomization, Holm over
bm25, rm3, hybrid_rrf, dgqe_soft and the five LLM systems.

- P1 DGQE vs CSQE; P2 DGQE vs CSQE with DGQE's evidence; P3 DGQE vs Q2D/PRF; P4 DGQE vs CoT/PRF.
- Secondary: CSQE vs KEQE (what the copied corpus sentences add); cost (LLM tokens and GPU
  time from `meta.json` vs judge pairs).
- No expectation is claimed: CSQE was strong in its paper; any outcome is reported.

## GPU part (same server as step 7)

1. `python scripts/export_llm_feedback_inputs.py` -> `server/dgqe_llm_baselines.zip` (22 MB):
   20,424 requests (32,160 generations), prompts up to ~4,900 tokens.
2. On the server `bash run.sh` (vLLM; falls back to Transformers if vLLM cannot start).
3. Unpack `dgqe_llm_outputs.zip` into `colab/outputs/` (-> `colab/outputs/llm_fb/`), then run
   the four `configs/*_llmfb.yaml` with `scripts/run_experiment.py`, once each (FiQA after
   the step 7 import).

## Config hashes
9bea45b473d21c0d44c60b35055ede8320e06ad39049b18a16e7d61bb8bb0995  configs/fiqa_en_test_llmfb.yaml
eaf71f099e3703667a12332d6081d97b75380b0f641e63a7f7c6011e4f7c3f14  configs/fiqa_tr_test_llmfb.yaml
7df3a4b603a38b9e9de0a96c11cef3b3356757975d73884bbb60e976356e64ea  configs/nfcorpus_heldout_notitle_llmfb.yaml
c67f4a30372a274110620101978fcd12767d16615c20fb77bab343576f32be8d  configs/nfcorpus_tr_heldout_llmfb.yaml

## Results, 19 December 2026 (hashes verified, each config run once)

vLLM 0.35.0, bfloat16; all 20,424 requests answered, no empty output. nDCG@10 / Recall@100:

| system | NFCorpus TR | NFCorpus EN | FiQA TR | FiQA EN |
|---|---|---|---|---|
| keqe | .243 / .229 | .342 / .292 | .142 / .391 | .211 / .537 |
| csqe | .281 / .254 | .368 / .317 | .172 / .394 | .262 / .533 |
| csqe_dense | .284 / .252 | .376 / .319 | - | - |
| q2d_prf | .283 / .252 | .366 / .293 | .185 / .425 | .266 / .557 |
| cot_prf | .281 / .245 | .367 / .290 | .186 / .437 | .270 / .574 |
| DGQE mMiniLM | .297 / .262 | .367 / .300 | .227 / .481 | .340 / .602 |

- Turkish NFCorpus, P1-P4: DGQE better in all four, +.013 to +.016 nDCG@10 (p_H .0008).
- English NFCorpus: no significant nDCG@10 difference (csqe_dense +.009 over DGQE, p_H .058);
  CSQE has **higher** Recall@100 (+.017, +.019; p_H .0008).
- FiQA: DGQE better than every one of them, +.040 to +.078 nDCG@10 (P1, P3, P4; p_H .0007).

### Problem: mixed-language Turkish texts

88% (NFCorpus) and 85% (FiQA) of the Turkish KEQE passages and about half of the Turkish CSQE
extractions contain Chinese, Japanese, Korean or Cyrillic characters. CSQE prescribes T=1.0 without
top-p / top-k limits; the greedy PRF texts (about 1%) and the T=0.7 HyDE texts (3%) are nearly clean.

Check defined before any CSQE result was seen (`configs/*_llmfb_clean.yaml`,
`scripts/clean_llm_feedback.py`): clean T=0.7 passages instead of KEQE; extractions unchanged.

| DGQE - system | TR csqe | TR csqe_dense | EN csqe | EN csqe_dense |
|---|---|---|---|---|
| nDCG@10, as published | +.016 (.0008) | +.013 (.0008) | -.001 (1.0) | -.009 (.058) |
| nDCG@10, clean passages | +.015 (.0004) | +.013 (.0004) | +.001 (.86) | -.006 (.18) |
| Recall@100, as published | +.009 (.018) | +.010 (.003) | -.017 (.0008) | -.019 (.0008) |
| Recall@100, clean passages | +.004 (.37) | +.004 (.37) | -.015 (.0004) | -.017 (.0004) |

The Turkish nDCG@10 result holds, the Recall@100 advantage over CSQE does not. The check does not
repair the extractions, so a Turkish CSQE with cleaner sampling could still be somewhat better.
