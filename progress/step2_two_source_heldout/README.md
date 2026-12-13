# Step 2: two-source feedback and a large held-out test (NFCorpus)

13 December 2026. Nothing in the report or the root README was changed.

## Questions

1. Does DGQE really beat RM3? In step 1 the gain was +0.019 on 323 queries, but not
   significant after the Holm correction (p = 0.079).
2. Is it better to take expansion terms from **both** retrievers, and can
   disagreement set the balance per query?

## Data: 1,524 held-out queries without duplicates

NFCorpus has 2,590 training queries that we had not used. Many are near-copies of
other queries (equal text, or at least 80% overlap of the relevant documents). Using
them directly would leak dev/test queries and make p-values too small.
`scripts/split_queries.py` removes them:

2,590 -> 2,300 (near-copies of dev/test dropped) -> 2,024 (one query per group)
-> **500 tune + 1,524 held-out**.

The documents are the same as in step 1; only the queries are new.

## Method: two-source feedback (`pool.source: both`)

The judge scores the top 10 of the dense **and** of the BM25 ranking. Both sides get
soft weights, and the feedback model is `beta * dense + (1 - beta) * BM25`. A passage
found by both counts twice. `beta` (`pool.share_mode`) is

- `fixed`: the same for all queries (chosen: 0.7);
- `disagreement`: moves with delta = 1 - RBO (chosen: 0.5 + 0.5 (delta - 0.5));
- `judge`: the dense side's share of the cross-encoder evidence.

## Protocol

Settings were chosen on tune + dev (`configs/nfcorpus_tune_two_source.yaml`). RM3 was
tuned again and became stronger (5 documents, 40 terms). The settings and five
hypotheses were written into `configs/nfcorpus_heldout_two_source.yaml`, which was
then run once. p_H is Holm-corrected over the 11 planned systems.

## Results (1,524 held-out queries)

| expansion of BM25 | nDCG@10 | R@100 | MAP | CE pairs |
|---|---|---|---|---|
| BM25, no expansion | 0.337 | 0.234 | 0.130 | 0 |
| RM3 | 0.355 | 0.284 | 0.154 | 0 |
| Dense PRF (top-5, no judge) | 0.371 | 0.295 | 0.163 | 0 |
| **DGQE soft** (step 1) | **0.376** | 0.306 | 0.167 | 10 |
| DGQE two-source, beta = 0.7 | 0.375 | **0.307** | **0.168** | 16 |
| *Hybrid RRF, for comparison* | 0.362 | 0.290 | 0.159 | 0 |

| fused with the dense run | nDCG@10 | R@100 | MAP |
|---|---|---|---|
| Hybrid RRF, no expansion | 0.362 | 0.290 | 0.159 |
| RM3 + dense | 0.370 | 0.312 | 0.170 |
| Dense PRF + dense | 0.367 | 0.313 | 0.170 |
| DGQE soft + dense | 0.369 | 0.320 | 0.172 |
| DGQE two-source + dense | **0.371** | **0.320** | **0.173** |

### Planned hypotheses

| | hypothesis | result |
|---|---|---|
| H1 | DGQE soft and two-source beat RM3 | **confirmed**: +0.021 nDCG@10, +0.023 R@100, +0.013 MAP (p_H = 0.001 each) |
| H2 | both beat dense PRF without a judge | **partly**: R@100 +0.011 (p_H = 0.001) and MAP +0.004 (p_H < 0.01), but nDCG@10 +0.004 is not significant (p = 0.10) |
| H3 | two sources beat one | **not supported**: -0.0002 nDCG@10 (p = 0.91) |
| H4 | share set by disagreement beats a fixed share | **not supported**: -0.0001 (p = 0.94) |
| H5 | the gain over RM3 is larger where the retrievers disagree most | **confirmed**: see below |

Also: BM25 expanded by DGQE soft is better than the hybrid (+0.014 nDCG@10, p_H = 0.001).
It still needs the dense run to find its feedback, so this is not a cheaper system.

## Disagreement: when does dense feedback help?

Queries in three equal groups by delta; gain in nDCG@10 over RM3:

| | low delta | middle | high delta | high - low |
|---|---|---|---|---|
| RM3 (value) | 0.529 | 0.389 | 0.146 | |
| Dense PRF | +0.002 | +0.015 | +0.032 | +0.030 (p = 0.001) |
| DGQE soft | +0.009 | +0.024 | +0.030 | +0.021 (p = 0.016) |
| DGQE two-source (H5) | +0.007 | +0.023 | +0.032 | **+0.025 (p = 0.002)** |

Where the retrievers agree, classic RM3 is nearly as good (+0.007, p = 0.14). Where
they disagree, BM25's own top passages are poor feedback and dense feedback is clearly
better. This answers the question of the proposal, *when* disagreement gives useful
feedback. How to state it correctly:

- It is a difference between groups. The rank correlation between delta and the gain
  is close to zero (+0.04, p = 0.15), so delta does not predict single queries.
- Dense PRF shows the same pattern, so it is a property of dense feedback, not of the
  judge.
- It was found on dev, seen again on tune, **not significant on the 323 test queries**
  of step 1 (+0.011, p = 0.53, for DGQE soft), and confirmed here. Report all four.

**Update (step 3):** the effect did not replicate as significant on English without
titles (+0.012, p = 0.16) or on Turkish (+0.008, p = 0.34), on the same 1,524 queries.
The direction holds every time, so the fair claim is a weak, consistent trend; see
`progress/step3_turkish_nfcorpus/README.md`.

## The disagreement pool

| feedback passages (soft weights) | nDCG@10 | R@100 |
|---|---|---|
| dense top-10 (DGQE soft) | 0.376 | 0.306 |
| only passages both retrievers rank high | 0.370 | 0.289 (p < 0.001) |
| BM25 top-10 | 0.364 | 0.295 |
| only the disagreement pool | 0.337 | 0.285 (p < 0.001) |

(p against DGQE soft, uncorrected.) Disagreement passages **alone** are poor feedback, as
in step 1. Without them recall drops, so they help as part of the dense top-10. Part of
that drop may come from the smaller feedback set (5.4 against 10 passages).

## Conclusion

- Use **DGQE soft** as the method. The two-source version adds cost and no quality.
- The judge's weights give a small gain over uniform weights (recall, MAP).
- Disagreement works as an **explanation of when** dense feedback is needed, not as a
  passage filter, a passage weight or a mixing weight.

## Limits

- One collection; the held-out queries share their documents with dev and test.
- Baselines and DGQE were tuned on the same queries, but DGQE with more settings.

## Reproduce

```bash
python scripts/download_beir.py nfcorpus
python scripts/split_queries.py data/nfcorpus --tune 500
python scripts/run_experiment.py configs/nfcorpus_tune_two_source.yaml
python scripts/run_experiment.py configs/nfcorpus_heldout_two_source.yaml
python scripts/expansion_analysis.py runs/nfcorpus_heldout_two_source --reference rm3 --systems dense_prf dgqe_soft dgqe_two_source
```

Scoring the passages takes about 1.5 hours on an i7-1065G7 without a GPU.
