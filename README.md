# DGQE: Disagreement-Guided Query Expansion for Turkish Retrieval

Term project for CS533 Information Retrieval Systems (Bilkent University, Fall 2026).

DGQE expands a BM25 query using passages that a dense retriever ranks high but
BM25 misses. A cross-encoder separates credible evidence from distractors, and
expansion terms are scored contrastively before the expanded lexical run is
fused with the dense run.

Work in progress.

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```
