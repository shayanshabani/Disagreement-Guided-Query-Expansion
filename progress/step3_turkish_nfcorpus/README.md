# Step 3: DGQE on Turkish (NFCorpus-TR)

13 December 2026. Nothing in the report or the root README was changed.

## Question

Steps 1 and 2 showed on English NFCorpus that soft-weight DGQE beats RM3. Does the
**same method, with the settings frozen on English**, also work for Turkish, the
language of the project? This is also where morphology and expansion meet: does
expansion still need the morphological analysis?

## Data: NFCorpus-TR

`selmanbaysan/nfcorpus-tr` on Hugging Face (the same author as SciFact-TR):

    python scripts/prepare_hf_beir.py selmanbaysan/nfcorpus-tr --name nfcorpus-tr
    cp data/nfcorpus/qrels/{tune,heldout}.tsv data/nfcorpus-tr/qrels/

- Same 3,633 documents, 3,237 queries, and **identical** qrels and ids as English
  NFCorpus (checked), so the 500 tune / 1,524 held-out split of step 2 is reused
  unchanged, and every Turkish result has an exact English counterpart.
- Abstracts and queries are machine-translated. **Titles are not** (all 3,633 are
  the English originals), so they are dropped (`use_title: false`), as for
  SciFact-TR in the report. For a fair English comparison,
  `configs/nfcorpus_heldout_notitle.yaml` also drops them on the English side.
- 73 of 3,237 queries are unchanged by the translation, almost all names
  ("Ancel Keys", "Burger King", "E. coli", "Flomax", "hesperidin").

## Protocol

1. **Tune (500 queries, `configs/nfcorpus_tr_tune.yaml`)**: 7 lexical setups
   (surface, F5, Snowball, Zeyrek stem, Zeyrek root, surface + Zeyrek stem,
   F5 + Zeyrek root) x {BM25, 5 RM3 settings, dense PRF, DGQE soft}.
   Fixed rules, written before looking at the results:
   - the lexical setup is the one with the best **plain BM25** nDCG@10 (so the choice
     does not favour any expansion method);
   - RM3 gets its best setting for that setup;
   - DGQE and dense PRF are **not tuned at all**: the English settings are reused.
2. **Held-out (1,524 queries, `configs/nfcorpus_tr_heldout.yaml`)**, run once, with
   hypotheses in the file header (sha256 recorded before the run).

## Tune results (500 queries, nDCG@10 / R@100 / MAP)

Dense alone (multilingual-e5-base): 0.243 / 0.229 / 0.106.

| lexical setup | BM25 | best RM3 | dense PRF | DGQE soft | hybrid RRF |
|---|---|---|---|---|---|
| surface | 0.231 | 0.249 (5/20) | 0.278 | **0.299** | 0.273 |
| F5 | 0.267 | 0.275 (5/40) | 0.297 | **0.313** | 0.288 |
| Snowball | 0.251 | 0.268 (5/40) | 0.284 | **0.311** | 0.285 |
| Zeyrek stem | 0.258 | 0.273 (5/40) | 0.297 | **0.313** | 0.284 |
| Zeyrek root | 0.264 | 0.276 (5/40) | 0.295 | **0.315** | 0.285 |
| surface + Zeyrek stem | 0.248 | 0.265 (10/40) | 0.286 | **0.306** | 0.281 |
| **F5 + Zeyrek root** | **0.273** | 0.284 (5/40) | 0.296 | **0.316** | 0.290 |

(English tune, step 2, for scale: BM25 0.349, RM3 0.363, dense PRF 0.377,
DGQE 0.385.)

What tune already shows:

- **Chosen setup: F5 + Zeyrek root**, RM3 5 docs / 40 terms / 0.5, the same RM3
  setting as English, and the same morphology winner as on SciFact-TR in the report.
- DGQE is the best expansion in **every** lexical setup, by +0.03 to +0.05 nDCG@10
  over RM3 (all p < 0.001 on tune), about twice the English margin.
- The judge matters more in Turkish: DGQE over unjudged dense PRF is +0.015 to
  +0.027 (English tune: +0.008).
- Morphology and expansion overlap: from surface to F5 + root, BM25 gains +0.042, but
  DGQE only +0.018. The dense feedback brings in some of the word forms that
  morphology would otherwise have to match. This is the secondary hypothesis below.

## Planned hypotheses (held-out)

- H1: DGQE soft > RM3 (nDCG@10, R@100, MAP; Holm over the 8 planned systems).
- H2: DGQE soft > dense PRF.
- H3: DGQE soft (BM25 output only) > hybrid RRF.
- H4: the gain of DGQE over RM3 is larger for the third of the queries with the
  highest disagreement than for the lowest third (as in English, step 2).
- Secondary: the morphology gain (F5 + root minus surface) is smaller for DGQE than
  for plain BM25 (`configs/nfcorpus_tr_heldout_surface.yaml`, same queries).

## Held-out results (1,524 queries, run once)

The sha256 of both held-out configs was the same before and after the runs.
Run times on the laptop (CPU): Turkish main 41 min, surface 5 min (cached judge
scores), English without titles 56 min (new embeddings + judge scores).

### Turkish, F5 + Zeyrek root (`runs/nfcorpus_tr_heldout`)

| system | nDCG@10 | R@100 | MAP |
|---|---|---|---|
| BM25 (F5 + root), no expansion | 0.262 | 0.219 | 0.099 |
| Dense alone (mE5-base) | 0.238 | 0.203 | 0.091 |
| RM3 | 0.274 | 0.250 | 0.117 |
| Dense PRF (top-5, no judge) | 0.287 | 0.256 | 0.121 |
| **DGQE soft** | **0.297** | **0.262** | **0.128** |
| *Hybrid RRF, no expansion* | *0.285* | *0.243* | *0.117* |
| RM3 + dense | 0.287 | 0.257 | 0.123 |
| Dense PRF + dense | 0.274 | 0.257 | 0.120 |
| DGQE soft + dense | 0.281 | 0.262 | 0.123 |

| hypothesis | result | nDCG@10 | R@100 | MAP |
|---|---|---|---|---|
| H1 DGQE > RM3 | **confirmed** | +0.023 (p_H < .001) | +0.012 (p_H < .001) | +0.011 (p_H < .001) |
| H2 DGQE > dense PRF | **confirmed** | +0.010 (p_H < .001) | +0.007 (p_H = .002) | +0.007 (p_H < .001) |
| H3 DGQE > hybrid RRF | **confirmed** | +0.012 (p_H = .001) | +0.020 (p_H < .001) | +0.011 (p_H < .001) |
| H4 larger gain at high delta | **not supported** | +0.008 (p = .34) | | |

- DGQE soft, with settings never tuned on Turkish, is the best system of the run on
  all three metrics. In English the judge only helped recall and MAP (step 2); in
  Turkish it also helps nDCG@10 (H2).
- **In Turkish, expanded BM25 alone beats everything fused with the dense run.**
  The Turkish dense run is weaker than BM25 (0.238 vs 0.262), so adding it back by RRF
  costs precision (DGQE 0.297 -> 0.281 with dense). The dense retriever is still
  useful, but as a *source of feedback*, not as a second ranking. This is the
  cleanest argument for the project's design: let the dense side pick passages, and
  let the judged passages change the BM25 query.

### Morphology after expansion (secondary)

Surface-only run on the same queries (`runs/nfcorpus_tr_heldout_surface`):

| system | surface | F5 + root | morphology gain |
|---|---|---|---|
| BM25 | 0.223 | 0.262 | +0.040 |
| RM3 | 0.240 | 0.274 | +0.034 |
| DGQE soft | 0.278 | 0.297 | **+0.019** |

- The morphology gain is about halved after DGQE expansion (difference +0.021,
  p < .001; R@100 +0.025, MAP +0.010, both p < .001). **Confirmed.**
- Morphology still helps DGQE (+0.019, p < .001), so the two are complementary,
  not interchangeable.
- DGQE on *surface* forms (0.278) beats BM25 *with* morphology (0.262, p < .001):
  dense feedback brings in more than a stemmer does. RM3 does not (0.240).

This ties the project's two halves together: the morphology study (report) and the
expansion study (steps 1-3) answer the same vocabulary-mismatch problem, and the
results show how much of one the other already covers.

### English vs Turkish on the same queries (no titles on either side)

| system | English, no titles | Turkish | gap |
|---|---|---|---|
| BM25 | 0.327 | 0.262 | -0.065 |
| Dense alone | 0.325 | 0.238 | **-0.087** |
| RM3 | 0.345 | 0.274 | -0.071 |
| Dense PRF | 0.361 | 0.287 | -0.075 |
| DGQE soft | 0.367 | 0.297 | -0.070 |
| Hybrid RRF | 0.353 | 0.285 | -0.068 |

- English without titles reproduces the step 2 pattern: DGQE > RM3 (+0.021 nDCG,
  +0.023 R@100, p_H < .001) and > dense PRF (+0.005, p_H = .038).
- The gain of DGQE over RM3 is the same in both languages (+0.021 English, +0.023
  Turkish). Translation costs the dense retriever most (-0.087), which is why
  fusing with dense hurts in Turkish but not in English.
- Part of the Turkish gap is the machine translation, not the language. With these
  data we cannot separate the two; we should say so in the report.

### What happened to the disagreement finding (H4)

Gain of DGQE soft over RM3 (nDCG@10), highest minus lowest third of delta:

| run | low | middle | high | high - low |
|---|---|---|---|---|
| English test, step 1 (323 q) | | | | +0.011 (p = .53) |
| English held-out, titles, step 2 | +0.009 | +0.024 | +0.030 | +0.021 (p = .016) |
| English held-out, no titles | +0.013 | +0.025 | +0.026 | +0.012 (p = .16) |
| Turkish held-out | +0.018 | +0.024 | +0.026 | +0.008 (p = .34) |

The direction is the same every time (DGQE helps least where the retrievers agree),
but it is significant in only one of four tests. The honest statement for the report:
*disagreement shows a weak, consistent trend, not a reliable effect*. Step 2's
"confirmed" H5 should be reported together with these non-replications. Turkish
queries also have higher delta overall (median 0.80 vs 0.71), so in Turkish there
are few "agreeing" queries left where DGQE could be skipped.

## Summary

1. **DGQE transfers to Turkish without retuning** and beats RM3, unjudged dense PRF,
   and hybrid RRF on 1,524 held-out queries (all Holm-corrected p <= .003).
2. In Turkish the best pipeline is **BM25 + morphology + DGQE, without fusing the
   dense run**.
3. DGQE covers about half of what morphology gives BM25; both together are best.
4. The disagreement signal did not replicate as a reliable effect. It remains a
   description of where expansion helps, not a method component.

## Files

- `configs/nfcorpus_tr_tune.yaml`, `configs/nfcorpus_tr_heldout.yaml`,
  `configs/nfcorpus_tr_heldout_surface.yaml`, `configs/nfcorpus_heldout_notitle.yaml`
- runs (gitignored): `runs/nfcorpus_tr_heldout`, `runs/nfcorpus_tr_heldout_surface`,
  `runs/nfcorpus_heldout_notitle`.
- `progress/step3_turkish_nfcorpus/tune_study.py`: the tune study (one context, the
  fused fields are switched per setup), output = the tune table above.
- To reproduce the H4 table:
  `python scripts/expansion_analysis.py runs/nfcorpus_tr_heldout --reference rm3 --systems dense_prf dgqe_soft --metrics ndcg@10`
