# Step 5: bug fixes and the final report

15 December 2026. The root README was not changed.

## Bug fixes

| bug | fix | effect on reported results |
|---|---|---|
| `scripts/export_latex_table.py` crashed when a system had no Holm p-value (outside `holm_family`) or a metric was missing | prints `--` for both; very small p as `<.001` | none (reporting script) |
| Zeyrek `mode: root` cut -mak/-mek from **every** lemma, also nouns (`yemekler` -> `ye`, `ekmek` -> `ek`) | new `mode: root_pos` cuts it only from verb lemmas (Zeyrek's `primary_pos`); `root` is kept as it was so all hashed configs reproduce; new test in `tests/test_text_and_bm25.py` | none measurable, see below |
| SciFact-TR dev configs said 810 queries | now 809 (`configs/scifact_tr_dev_*.yaml`, comments only) | none |

### Zeyrek fix: sensitivity check

55 of 85,319 cached word forms change (mostly yemek, parmak, ekmek, mercimek, basamak).
`configs/nfcorpus_tr_heldout_rootpos.yaml` re-runs the Turkish held-out systems of H1-H3
with `root_pos` (same 1,524 queries; a check, not a new hypothesis):

| system | nDCG@10 root -> root_pos | largest change on any metric |
|---|---|---|
| BM25 | 0.2623 -> 0.2622 | 0.0001 |
| RM3 | 0.2743 -> 0.2741 | 0.0002 |
| dense PRF | 0.2865 -> 0.2862 | 0.0003 (p = .09) |
| DGQE | 0.2969 -> 0.2969 | 0.0000 |
| hybrid RRF | 0.2852 -> 0.2852 | 0.0001 |

H1-H3 give the same results with `root_pos` (DGQE vs RM3 +0.0228, vs dense PRF +0.0107,
vs hybrid +0.0117, all p_H < .001). The report says this in Section 5.5.

## Final report (`report/main.tex`, 10 pages with references)

Rewritten from the interim working record into a paper about the whole project:

- Title "Judged Dense Feedback for Turkish Query Expansion", DGQE kept as the project
  and method name (the disagreement pool is reported as what did not work).
- Graphical abstract (`teaserfigure`): pipeline on a real held-out query + result plot.
- Figures (all new, `report/figures/make_final_figures.py`, reads the runs):
  problem (who finds which relevant documents), method diagram (TikZ), main results
  with bootstrap CIs, parameter study (T, k, n_T, alpha), morphology x expansion,
  disagreement thirds.
- Algorithm box with line numbers referenced in the text.
- Tables: collections, systems, feedback pools, main held-out results, all planned
  hypotheses with Holm p (H1-H4, M, G1-G3, R1-R4), cost, morphology, delta thirds,
  examples, code map.
- A "Changes from the proposal" paragraph lists the six deviations (Discussion).
- Interim (SciFact) results are summarised in Section 5.1 only; the full interim
  record is `report/final_interim.pdf` and the git history of `main.tex`.
- New references: NFCorpus, NFCorpus-TR, Qwen2.5, vLLM, AWQ.

Build: `cd report && tectonic main.tex` (or pdflatex + bibtex). Figures:
`python report/figures/make_final_figures.py` (needs the runs of steps 1-4).

## Still open for the final version

- Shorten to about 8 pages (candidates: Table 4 pools, Table 10 examples, Section 8).
- Check the author list and the title with the group.
- Slides for 22 December.
