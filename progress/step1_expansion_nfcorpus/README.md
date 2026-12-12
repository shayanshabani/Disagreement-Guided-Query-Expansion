# Step 1: an expansion study on an English collection (NFCorpus)

12 December 2026. Nothing in the report or the root README was changed.

## Why this step

- The tables of the report mix retrieval systems with expansion methods, and most
  expansion results are fused with the dense run, which hides the effect of the
  expansion. Here the main comparison is **expansion against expansion, on BM25
  output only**.
- SciFact has 1.13 relevant documents per query and sentence-long queries, so
  expansion has little to add. NFCorpus has 3,633 documents, queries of about
  3 words in lay language, medical abstracts as documents and 35-38 relevant
  documents per query. It is small enough for a laptop.

## What was wrong with DGQE

The judge used a cut-off (tau_pos = 0.5) on cross-encoder probabilities. On the
NFCorpus dev pools 61% of the scored passages get a probability below 0.02, and
8% of those are still relevant. With the settings of the report DGQE expanded
only 8% of the dev queries, so it was nearly identical to BM25.

## What changed in the code

| change | where |
|---|---|
| `evidence.mode: soft`: no cut-off; every pooled passage gives terms, weighted by the softmax of the judge's scores | `method/evidence.py` |
| `evidence.negatives: mirror`: N from passages BM25 ranks high and dense ranks low | `method/evidence.py`, `pipeline.py` |
| `pool.boost`: more weight for passages on which the retrievers disagree | `method/disagreement.py`, `pipeline.py` |
| cross-encoder scores cached in `cache/ce_*.json` | `context.py`, `experiment.py` |
| faster MMR and term counts, same output | `method/selection.py`, `retrieval/bm25.py` |
| `scripts/expansion_analysis.py`: gain of each method by disagreement level | new |
| 4 new tests; `matplotlib` added to `requirements.txt` | `tests/test_method.py` |

All defaults are unchanged, so the old configs run the same method as before.

## Protocol

Settings were chosen on the 324 dev queries (`configs/nfcorpus_dev_expansion.yaml`,
about 30 systems), then written to `configs/nfcorpus_test_expansion.yaml`, which
was run once on the 323 test queries. RM3 and dense PRF were tuned on dev too.
BM25 uses one Snowball-stemmed field. `dgqe_report` uses the settings of the report
(disagreement pool, tau_pos = 0.5) on this field.

`dgqe_soft`: dense top-10, soft weights with T = 3, 20 terms, alpha = 0.5, MMR 0.7,
contrastive score, no negatives, no gate.

## Test results (323 queries)

| expansion of BM25 | nDCG@10 | R@100 | MAP | nDCG vs BM25 |
|---|---|---|---|---|
| BM25, no expansion | 0.327 | 0.248 | 0.153 | |
| DGQE, settings of the report | 0.328 | 0.254 | 0.154 | +0.001 (p = 0.82) |
| RM3 | 0.347 | **0.314** | 0.181 | +0.020 |
| Dense PRF (top-5, no judge) | 0.359 | 0.308 | 0.189 | +0.032 |
| **DGQE soft** | **0.365** | **0.314** | **0.190** | **+0.038** |

RM3, dense PRF and DGQE soft are all significantly better than BM25 (Holm p < 0.001).

| fused with the dense run | nDCG@10 | R@100 | MAP |
|---|---|---|---|
| Hybrid RRF, no expansion | 0.357 | 0.304 | 0.181 |
| RM3 + dense | 0.358 | **0.342** | **0.191** |
| Dense PRF + dense | 0.349 | 0.330 | 0.188 |
| DGQE soft + dense | 0.357 | 0.328 | **0.191** |

### Supported on dev and test
- Soft weights beat the cut-off at 0.5 with the same pool: +0.037 on dev, +0.022 on
  test (p < 0.001, uncorrected ablation).
- DGQE soft makes BM25 significantly better, and BM25 + DGQE soft reaches the level of
  the hybrid (0.365 against 0.357, p = 0.20) without fusing the dense ranking.
- Expansion also improves the hybrid in Recall@100 (+0.024) and MAP (+0.010)
  (Holm p < 0.01), but not in nDCG@10.

### Not shown
- **Better than RM3:** +0.019 nDCG@10, p = 0.013, but p = 0.079 after Holm. Recall@100
  is equal, and in the hybrid RM3 has the higher Recall@100.
- **Better than dense PRF:** +0.006, p = 0.17. The effect of the judge's weights alone
  (same 10 passages) is +0.014 on dev (p = 0.004) and +0.008 on test (p = 0.056).

## What about disagreement?

| idea | dev | test |
|---|---|---|
| Disagreement passages as the only feedback | worse, -0.046 | worse, -0.043 (p < 0.001) |
| Only passages both retrievers agree on | worse, -0.022 (p = 0.002) | no difference, -0.003 (p = 0.66) |
| More weight for disagreement passages (boost 3) | worse, -0.007 | not run |
| Negatives from the mirror pool | R@100 -0.010 (p < 0.001) | R@100 -0.003 (p = 0.002) |
| Adaptive gate on disagreement | R@100 -0.008 (p = 0.004) | not run |

On dev, the advantage of DGQE soft over RM3 grew with disagreement: +0.008, +0.032
and +0.076 nDCG@10 in the low, middle and high third. We stated this as a hypothesis
before seeing any test result, and **the test set did not confirm it**: -0.009, +0.065, +0.001.
Only the middle third is consistent. On this evidence alone it must not be reported as
a finding. (Update: [step 2](../step2_two_source_heldout/README.md) tested it again on
1,524 new queries and confirmed it.)

So the disagreement pool as proposed does not work as a feedback source here either,
although 10% of its passages are relevant (0.6-1.0% on SciFact).

## Examples (dev)

- *Prozac* (+0.93): antidepress, depress, serotonin, fluoxetin
- *ALS* (+0.63): amyotroph, lateral, sclerosi, neurotoxin
- *sodium bicarbonate* (-0.57): alkalosi, soda, patient, ingest, case, arrest, two, week.
  The query was already specific, and several added words are generic.

## Limits

- One collection and 323 test queries: differences of 0.01-0.02 are hard to confirm.
- The dev settings were picked from about 30 systems, so dev gains are optimistic.
- The test set has now been used once. Further tuning must not use it.
- `ms_per_query` is not comparable between systems when cross-encoder scores are cached.

## Reproduce

```bash
python scripts/download_beir.py nfcorpus
python scripts/run_experiment.py configs/nfcorpus_dev_expansion.yaml
python scripts/run_experiment.py configs/nfcorpus_test_expansion.yaml
python scripts/expansion_analysis.py runs/nfcorpus_test_expansion --reference rm3 --systems dense_prf dgqe_soft
```

On an i7-1065G7 without a GPU, embedding the corpus takes about 20 minutes and scoring
the passages about 30-40 minutes per split. Later runs read both from the cache.
