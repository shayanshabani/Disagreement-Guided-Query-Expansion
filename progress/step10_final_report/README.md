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
  (step 6). It is not marked as significant; the table caption says so.
- KEQE is only in the text, as CSQE without the copied sentences. So the report counts 13 baselines, 6 with an LLM.
- The comparisons that were added after the first NFCorpus results are named in Section 4.

Build: `cd report && tectonic final_report.tex`
