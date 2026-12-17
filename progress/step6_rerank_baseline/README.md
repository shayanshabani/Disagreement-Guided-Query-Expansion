# Step 6: is expansion a better use of the judge than reranking?

17 December 2026. The report is not changed yet.

## Question

DGQE spends 10 cross-encoder pairs per query on weighting feedback passages. The obvious
alternative is to rerank with the same judge. `scripts/rerank_study.py` compares them on the
1,524 held-out queries (Turkish; English without titles), with both judges.

## Plan (written before the first run)

The baselines have no settings to tune. The DGQE held-out results were already known when
these baselines were added, so this is an added comparison, not part of the original plan.

Same cost, 10 pairs (scores already cached, runs on the laptop):

- K1: DGQE vs `dense_rr10` (dense run, top-10 reranked)
- K2: DGQE vs `bm25+dense_rr10` (RRF of BM25 and the reranked dense run)

Needs new scores (`colab/dgqe_rerank100.ipynb`):

- K3: DGQE vs `hybrid_rr10` (hybrid run, top-10 reranked; same cost)
- K4: `dgqe_rr100` vs `hybrid_rr100`: does expansion still help when both are reranked to
  depth 100?
- K5: DGQE (10 pairs) vs `hybrid_rr100` (100 pairs)

Two-sided paired randomization tests on nDCG@10, Recall@100 and MAP; Holm within each
language, judge and metric, over K1-K2 and over K3-K5.

## Results with 10 pairs (K1, K2)

Held-out, 1,524 queries per language; took 47 s from the saved runs and cached scores.

| system | pairs | TR nDCG@10 | TR R@100 | TR MAP | EN nDCG@10 | EN R@100 | EN MAP |
|---|---|---|---|---|---|---|---|
| Hybrid RRF | 0 | .285 | .243 | .115 | .353 | .289 | .152 |
| dense_rr10, mMiniLM | 10 | .247 | .203 | .095 | .325 | .269 | .136 |
| bm25+dense_rr10, mMiniLM | 10 | .287 | .241 | .117 | .353 | .285 | .153 |
| **DGQE, mMiniLM** | 10 | **.297** | **.262** | **.126** | **.367** | **.300** | **.163** |
| dense_rr10, bge | 10 | .257 | .203 | .101 | .334 | .269 | .143 |
| bm25+dense_rr10, bge | 10 | .287 | .241 | .116 | .353 | .285 | .153 |
| **DGQE, bge** | 10 | **.304** | **.267** | **.130** | **.372** | **.301** | **.165** |

| nDCG@10 | TR mMiniLM | TR bge | EN mMiniLM | EN bge |
|---|---|---|---|---|
| K1 DGQE - dense_rr10 | +.050 | +.047 | +.042 | +.038 |
| K2 DGQE - bm25+dense_rr10 | +.010 (p_H .0015) | +.017 | +.014 | +.020 |

Every other p_H is at most .0003, also for Recall@100 and MAP. With 10 judge pairs,
choosing expansion terms is a better use of the judge than reranking the same passages.
This does not say anything yet about reranking 100 passages (K3-K5).

MAP here is computed on rankings cut at 1,000 documents. The tables of steps 2-4 and the
report use the uncut fused rankings, so MAP of fused systems is up to .0015 higher there
(hybrid TR .1168 against .1153, DGQE TR .1275 against .1264). nDCG@10 is identical (checked
per query).

## Depth 100: waiting for Colab

- `scripts/export_rerank_inputs.py` wrote `colab/send_to_friend/dgqe_rerank100_inputs.zip`
  (gitignored): top-100 of the hybrid and DGQE runs, 449k pairs for mMiniLM, 451k for bge.
- `colab/send_to_friend/dgqe_rerank100.ipynb` scores them; about 75 min on an L4, estimated
  from the bge and mMiniLM speeds of step 4. Dry-run on the laptop with 40 pairs per set,
  including a simulated disconnect.
- The returned zip is unpacked into `colab/outputs/`, then
  `python scripts/rerank_study.py --scores colab/outputs/rerank100`.
