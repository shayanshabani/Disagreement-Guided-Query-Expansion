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
