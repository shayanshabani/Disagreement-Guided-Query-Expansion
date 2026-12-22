# Step 11: final presentation (22 Dec 2026)

Files in `presentation/`:

- `DGQE_Final_Slides.pptx` / `.pdf`: 20 slides with the proposal template (colours, Bilkent logos,
  "n / N" slide numbers, footer). The speaker script is in the slide notes.
- `DGQE_Final_Script.md`: the script for the four speakers, with timings.
- `make_slides.py`: builds the deck and the script. Needs `python-pptx`.
  PDF: `soffice --headless --convert-to pdf DGQE_Final_Slides.pptx`.
- `assets/`: the two logos (from the proposal deck) and the parameter figure
  (`report/figures/final_params.pdf` as PNG).

The friend's deck (`DGQE_Final_Presentation.pptx`) and the proposal deck were not changed.

Structure (10 minutes; about 8 minutes of speech at 140 words/min, the rest for hand-overs):

| Part | Slides | Time |
|---|---|---|
| Introduction: query expansion, Turkish morphology, problem, RQ1–RQ5 | 1–5 | 2:00 |
| Related work: families, comparison table (checks only) | 6–7 | 1:00 |
| Methodology: pipeline, algorithm, soft weights | 8–9 | 1:20 |
| Results: setup, RQ1–RQ5, when to fuse, robustness, conclusion | 10–18 | 3:35 |

All numbers come from `report/final_report.tex`. Charts are native PowerPoint charts, so values can be
checked in PowerPoint. The losses are on the slides too: English is level with the LLM methods, and on FiQA
DGQE alone is below the hybrid and HyDE (EN). The disagreement pool was the worst feedback source.

Update: the running example (slide 8, the graphical abstract of both reports, and the examples table of
`main.tex`) is now held-out query PLAIN-2791, "Gargılamak Ortak Soğuk Algınlığını Önleyebilir mi?"
("Can gargling prevent the common cold?"). nDCG@10: BM25 0.22, RM3 0.18, dense PRF without judge 0.08,
DGQE 0.61. DGQE's first Zeyrek-root term is "gargara", the correct Turkish word that the machine
translation missed; the no-judge run does not find it.
