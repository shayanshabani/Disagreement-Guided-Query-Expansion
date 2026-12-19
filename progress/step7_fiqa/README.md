# Step 7: a second domain, FiQA (finance)

17 December 2026. The report is not changed yet.

## Data

English FiQA (BEIR) and `selmanbaysan/fiqa-tr`: the same 57,638 documents, the same 648 test
queries and identical judgments (checked); 2.6 relevant documents per query, no titles. The
Turkish texts are machine translations (95 words per document, 133 in English).

## Plan (written and hashed before any FiQA result)

Nothing is tuned on FiQA. Fields, RM3, dense PRF and DGQE settings are the NFCorpus ones.
Turkish is the main test, English the matched comparison. Main metric nDCG@10; also
Recall@100 and MAP. Two-sided paired randomization tests.

- F1: DGQE vs RM3. F2: DGQE vs dense PRF. F3: DGQE vs hybrid RRF.
  (Holm over the eight planned systems, as in step 3; mMiniLM judge.)
- The same with the bge judge, as a second analysis.
- Same-cost reranking as in step 6: K1, K2 (and K3, K5 from the hybrid top-100 scores).

Expectation, stated in advance: expansion may not help here, because there are few relevant
documents per query; on SciFact (1.1 per query) no expansion beat the hybrid. The result is
reported either way.

Added 18 December (before any FiQA result), so that the server also writes the pseudo-documents:
- L1: DGQE (mMiniLM) vs query2doc, L2: DGQE vs HyDE, with Qwen2.5-7B-Instruct, 8 samples,
  T=0.7, 128 tokens, as for NFCorpus (`configs/fiqa_*_test_llm.yaml`). The texts come from
  Transformers `generate` instead of vLLM; same model and sampling settings.
b803b7ffe04c5d39c9d5f94a8bc5d2c9f831778b36bc3754528ebef91da62dbc  configs/fiqa_en_test_bge.yaml
b634b731bf0bf4106d751fd09aee5d0b6384b7133b315cd68118732333d2c1af  configs/fiqa_en_test.yaml
a3ee75df2c6b8f3e45800404425d01b1b789a4dde48ae8b3d182011a334428e8  configs/fiqa_tr_test_bge.yaml
67ef98a1945b73ae6af501a5bcbd3b0c791b5d7a5f78b9dd7af4fa0184726577  configs/fiqa_tr_test.yaml

## GPU part (a friend's server)

1. `python scripts/export_fiqa_inputs.py` -> `server/dgqe_fiqa_server.zip` (39 MB, gitignored):
   `server/fiqa/{README.txt,run.sh,run_gpu.py}`, the texts, BM25 rankings and known values.
2. On the server `bash run.sh`: E5 embeddings of both collections, then both judges on the
   dense top-20 and the hybrid top-100 (DGQE needs the dense top-10; the margin covers
   rounding of the embeddings to 16 bits). It stops if 20 known embeddings or 100 known
   judge scores per model do not match.
   Then Qwen2.5-7B writes 8 pseudo-documents per query (both languages); this part saves after
   each batch and continues where it stopped.
3. Unpack `dgqe_fiqa_outputs.zip` into `colab/outputs/`, then
   `python scripts/import_fiqa_outputs.py colab/outputs/fiqa` and the six
   `configs/fiqa_*_test*.yaml` with `scripts/run_experiment.py`, once each.
488b2a8a30676acc9a884b6558b79f3f68487cd327403d47d237646c8b11b051  configs/fiqa_en_test_llm.yaml
00a0d4089c843c94698c3c319575a0549dd33a4af0280344817f545b1c4d5d10  configs/fiqa_tr_test_llm.yaml

## Results, 19 December 2026 (hashes verified, each config run once)

648 queries. RTX PRO 6000 Blackwell. nDCG@10 / Recall@100:

| system | TR | EN |
|---|---|---|
| BM25 | .176 / .440 | .249 / .548 |
| dense | .223 / .499 | .393 / .718 |
| hybrid RRF | .241 / .540 | .377 / .717 |
| RM3 | .162 / .422 | .229 / .526 |
| dense PRF | .206 / .458 | .312 / .592 |
| query2doc | .183 / .450 | .262 / .578 |
| HyDE | .219 / .512 | .373 / .732 |
| DGQE mMiniLM | .227 / .481 | .340 / .602 |
| DGQE bge | .241 / .496 | .364 / .618 |
| DGQE + dense, mMiniLM | .257 / .556 | .410 / .740 |
| DGQE + dense, bge | .265 / .552 | .425 / .738 |
| hybrid_rr10, mMiniLM / bge (nDCG@10) | .260 / .271 | .388 / .417 |
| hybrid_rr100, mMiniLM / bge (nDCG@10) | .270 / .303 | .371 / .428 |

- F1 (vs RM3) and F2 (vs dense PRF): DGQE better, both languages and judges (p_H <= .0072).
- F3 (vs hybrid) is **not** confirmed: TR -.014 (p_H .19), EN -.036 (p_H .0007); with bge +.001
  and -.013, not significant. Recall@100 is clearly lower.
- DGQE + dense (a planned system) beats the hybrid: TR +.016 (p_H .010), EN +.034 (.0007); bge +.025
  and +.049 (.0007).
- Reranking (K1, K3, K5): better than plain DGQE in every case (p_H <= .037). Post hoc, DGQE + dense
  vs hybrid_rr10 at equal cost: TR -.003 and -.006, EN +.023 (p .002) and +.008; only the EN mMiniLM
  difference is significant.
- L1 (vs query2doc): DGQE better, +.044 TR, +.078 EN (p_H .0005). L2 (vs HyDE): TR +.008 (n.s.),
  EN -.032 (p_H .005); HyDE has dense output.
- 21 of the 64,800 EN hybrid top-100 pairs had no score (ranks 90-100, none relevant); they were
  placed below the scored ones.

Reading: BM25-based expansion is limited here because the dense retriever is much stronger than BM25.
