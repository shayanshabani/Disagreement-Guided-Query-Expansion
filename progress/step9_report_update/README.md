# Step 9: report updated with steps 6-8

19 December 2026. `report/main.tex` (12 pages), built with `cd report && tectonic main.tex`.

New in the report:

- Section 5.3: LLM baselines that read documents (CSQE, Q2D/PRF, CoT/PRF), Table 7, the mixed-language
  problem of the Turkish texts and its check; server times in the cost table.
- Section 5.4: expansion or reranking with the same judge, Table 9.
- Section 5.5: FiQA, Table 10 and Figure 5 (DGQE and DGQE + dense against every baseline on four test sets).
- Abstract, contributions, related work, setup, protocol, discussion, limitations, conclusion and code table.
- CSQE added to the graphical abstract, CSQE and CoT/PRF to the main figure.

Claims that became narrower: DGQE beats the hybrid on NFCorpus only (on FiQA after fusion with the dense
run); in English it ties with the document-reading LLM methods; reranking is better than unfused DGQE on
FiQA. The report also says that the reranking and CSQE / PRF comparisons were added after the DGQE
NFCorpus results were known, and that MAP of fused runs is computed on uncut lists.

Exploratory numbers used only in the text (uncorrected): DGQE + dense vs hybrid_rr10 on FiQA, and the
dense - BM25 gap against the gain from fusion over the four test sets.

Open: shorten to the page limit (if 8 pages apply), then the slides.
