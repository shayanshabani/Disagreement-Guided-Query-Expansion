# Step 10: 8-page final report

`report/final_report.tex` / `.pdf` is the version to submit (8 pages with references, ACM format).
`report/main.tex` / `.pdf` is the long version (12 pages) and was not changed.

No new experiments. What is different from the long version:

- Five research questions in the introduction, answered one by one in the conclusion.
- One table with all systems on the four test sets. It is generated from `runs/`:
  `PYTHONPATH=src python report/figures/make_results_table.py` -> `report/figures/results_table.tex`.
  The marks use Holm over all rows of a column, compared with DGQE with the same judge.
- New table that compares DGQE with the closest methods, and one table for the design choices.
- A short program report (Section 8), as the course asks.

Notes:

- Rerank 10 with bge on Turkish NFCorpus has p_H = .043 over the column but .065 in its planned family
  (step 6). Since the review below it is marked like every other cell (one rule for the whole table);
  Section 5.3 gives both p-values and does not count it as confirmed.
- KEQE is only in the text, as CSQE without the copied sentences. So the report counts 13 baselines, 6 with an LLM.
- The comparisons that were added after the first NFCorpus results are named in Section 4.

Build: `cd report && tectonic final_report.tex`

## Revision after an external review (Dec 22, 2026)

An outside review (not committed) checked the report. We applied the points that were correct:

- **Name:** DGQE now stands for *Dense-Guided* Query Expansion. The introduction says that the
  proposal used *Disagreement*-Guided and why the disagreement condition was removed. The title is unchanged.
- **Wording:** "no training" became "pretrained models, no additional training"; "level with" was
  replaced by "the difference was not significant" everywhere; a non-significant result is no longer
  described as equality; the "first measurement" claim and the "half of stemming" claim were softened.
- **Facts made precise:** how the 1,524 held-out queries were built (training split, near-duplicates =
  same normalized text or Jaccard >= 0.8 of the relevant documents, 500 tune queries; differs from the
  BEIR test set); what was tuned where (English dev for the parameters, BM25 for the Turkish fields,
  only T for bge); the cost table covers model inference only and the LLM time is for the four
  baselines together; the 14B "clean" texts and the clean CSQE check are defined; the fourth
  disagreement test (English test set, +0.011, p = .53) is named; bootstrap intervals are marked as
  unadjusted; reranking cannot change Recall@100.
- **Implementation details added:** softmax on raw logits, MMR mu = 0.7 and its similarity, weight
  normalization before alpha, RRF k = 60, BM25 k1 = 0.9 / b = 0.4, passage lengths, 10^4 permutations
  and bootstrap samples.
- **Table 4:** `make_results_table.py` no longer has the one exception, so one rule marks every cell.
  Only that cell changed.
- **ACM format:** the report now uses `sigconf` without `nonacm`: one affiliation block per author, the
  rights-retained copyright box, the ACM Reference Format block and running heads, as in the Overleaf
  template. Still 8 pages including references.

Not changed: the paper title, and `report/main.tex` (the long version still uses the old name).

## Second review round (Dec 22, 2026)

A second, longer outside review (not committed). Applied after checking the code and stored runs:

- **ACM metadata removed again** (`nonacm`, no ACM Reference Format, no copyright box): a course
  report should not look like a published ACM paper. The two-column layout, author blocks, CCS
  concepts and keywords stay; the course name is back in the subtitle.
- **Method text matches the code:** `p_coll(t) = cf(t) / total tokens` (`BM25Index.collection_prob`);
  `log+(x) = max(0, log x)`; MMR divides the scores by the maximum score first (`mmr_select`), and
  term similarity is the mean of the co-occurrence cosine over the feedback passages plus the hybrid
  top-30 (`context_docs: 30`) and the character-trigram Jaccard; original query terms are weighted
  by their count in the query, expansion terms by S(t), each group normalized, then mixed with alpha.
- **Exact checkpoints** from the configs. The 14B model was `Qwen/Qwen2.5-14B-Instruct-AWQ`
  (the review suggested the non-AWQ name, which we did not use).
- **Two p-values added to Table 6** (computed now, same test as the other rows: paired randomization,
  10^4 permutations, seed 13, uncorrected): dense top-10 vs BM25 top-10 feedback, held-out,
  -0.0119, p = 0.0007 (`runs/nfcorpus_heldout_two_source`, `soft_pool_lexical_topk`); KL score vs
  the proposal's IDF score, English dev, -0.0094, p = 0.041 (`runs/nfcorpus_dev_expansion`,
  `soft_eq1`). The other rows reproduce exactly (-0.0387; -0.0002, p = 0.91).
- **Checked, no change needed:** the text differences are computed before rounding (e.g. EN DGQE - RM3
  = 0.0214); the reranking code sorts by descending score, keeps ids aligned and keeps the tail order,
  so the drop of mMiniLM rerank-100 on NFCorpus is real (the same code improves FiQA and bge); the
  eight LLM texts per query are 2 shared KEQE + 2 + 2 extractions + Q2D/PRF + CoT/PRF; GPU = RTX PRO
  6000 Blackwell; the disagreement p = 0.016 is a single uncorrected test.
- **Text:** 14B paragraph (both query2doc and HyDE: -0.002, p_H = 0.90), rerank-100 bge case
  (0.310 vs 0.304, p_H = 0.18) and a possible reason for the mMiniLM rerank-100 drop, HyDE/FiQA
  wording, fusion stated as an observation, Figure 4 "selected baselines", Table 5 text count,
  Table 6 caption, Discussion (why it works, when to use it, scalable/dynamic/robust qualified),
  conclusion rewritten as prose that still names RQ1-RQ5, and the minor wording list.
- **Not added:** reasons why CSQE with DGQE's passages ran only on NFCorpus and DGQE + dense with bge
  only on FiQA; the stored notes do not give a clear reason, so the table keeps "--: not run".
- To stay at 8 pages, the wording was tightened and three plots and the pipeline diagram were made
  slightly smaller; no result, table or figure was removed.

## Third review round (Dec 22, 2026)

Three small points, all applied:
- Algorithm 1 now shows the BM25 ranking L and H = top-30 of RRF(L, D) (lines 1-2; line numbers
  unchanged, so the graphical abstract still matches), and line 7 says MMR co-occurrence uses C and H.
  This is what the code does (`SearchContext.hybrid_ranking`, `DGQEConfig.context_docs = 30`).
- Section 5.1 no longer says "better than every baseline with no more cross-encoder calls"; it says
  DGQE beat all expansion and retrieval baselines and points to Section 5.3 for reranking.
- The conclusion no longer says "much lower inference cost"; it says DGQE needs ten cross-encoder
  evaluations per query and no LLM generation.
A few sentences were shortened to stay at 8 pages.
