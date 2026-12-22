"""Dense-Guided Query Expansion (DGQE).

The method was proposed as Disagreement-Guided Query Expansion; the final version uses
the judged dense top-k (configs: pool.source dense_topk, evidence.mode soft), so the name
changed while the acronym stayed. The disagreement options remain for the ablations.

Sub-packages
------------
data        BEIR-format dataset loading.
text        Tokenisation, Turkish-aware lowercasing, stopwords, normalisers
            (surface, prefix truncation "F5", character n-grams, lemma hook).
retrieval   BM25 (weighted queries), dense bi-encoder, fusion, cross-encoder.
feedback    Classical feedback models: RM3 (sparse) and Rocchio (dense).
method      The proposed method: disagreement measurement / gating, evidence
            partitioning, contrastive term scoring, MMR selection, pipeline.
baselines   One function per comparison system, collected in a registry.
evaluation  Metrics, robustness (RI, win/tie/loss), significance testing.
generation  Text-generator interface (HyDE / query2doc; diffusion LLM hook).
utils       Run I/O and timing helpers.
"""

__version__ = "0.1.0"
