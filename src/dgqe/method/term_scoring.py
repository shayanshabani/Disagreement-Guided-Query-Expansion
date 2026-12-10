"""Scoring candidate expansion terms from positive (P) and negative (N) evidence.

Two scorers:

``proposal`` - Eq. (1) of the proposal, a Rocchio-style (Rocchio 1971)
    positive-minus-negative occurrence score weighted by IDF:
        S(t) = IDF(t) * [ sum_{d in P} w_d 1[t in d]  -  lam/|N| sum_{d in N} 1[t in d] ]

``contrastive`` (default, revised) - a KL-contribution contrast
    (cf. Carpineto et al. 2001 for KLD-based expansion). With
    p_P(t) = sum_{d in P} w_d tf(t,d)/|d|,  p_N(t) = mean_{d in N} tf(t,d)/|d|,
    and collection model p_C(t):
        S(t) = p_P(t) log+(p_P/p_C)  -  lam * p_N(t) log+(p_N/p_C)
    It uses term frequency, contrasts against the whole collection (so common
    terms present in every feedback passage are not over-rewarded), and
    penalises terms that are *characteristic* of distractors, not merely
    present in them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from dgqe.feedback.term_stats import document_frequency, feedback_language_model
from dgqe.retrieval.bm25 import BM25Index


@dataclass
class TermScoringConfig:
    scorer: str = "contrastive"   # contrastive | proposal
    lam: float = 0.5              # distractor penalty (0 disables N)
    min_term_len: int = 3
    min_df_in_pos: int = 2        # term must appear in >= min(this, |P|) positive passages


def _is_valid(term: str, min_len: int) -> bool:
    return len(term) >= min_len and not term.isdigit()


def candidate_terms(index: BM25Index, positive: list[str], query_terms: Iterable[str],
                    cfg: TermScoringConfig, external: Iterable[str] = ()) -> set[str]:
    """Terms from P that are not query terms and pass basic filters.

    `external` terms (e.g. proposed by an LLM / diffusion model) are kept only
    if they are *attested* in P - the same rule the proposal states.
    """
    q = set(query_terms)
    df = document_frequency(index, positive)
    need = min(cfg.min_df_in_pos, len(positive))
    cands = {t for t, n in df.items() if n >= need and t not in q and _is_valid(t, cfg.min_term_len)}
    attested = {t for t in external if t in df and t not in q}
    return cands | attested


def _log_plus(a: float, b: float) -> float:
    return max(0.0, math.log(a / b)) if a > 0 and b > 0 else 0.0


def score_terms(index: BM25Index, candidates: set[str], positive: list[str],
                pos_weights: list[float], negative: list[str],
                cfg: TermScoringConfig) -> dict[str, float]:
    if not candidates or not positive:
        return {}
    if cfg.scorer == "proposal":
        pos_sets = [set(index.doc_term_counts(index.doc_pos[d])) for d in positive]
        neg_sets = [set(index.doc_term_counts(index.doc_pos[d])) for d in negative]
        out = {}
        for t in candidates:
            pos = sum(w for w, s in zip(pos_weights, pos_sets) if t in s)
            neg = (cfg.lam / len(neg_sets)) * sum(t in s for s in neg_sets) if neg_sets else 0.0
            out[t] = index.term_idf(t) * (pos - neg)
    elif cfg.scorer == "contrastive":
        p_pos = feedback_language_model(index, positive, pos_weights)
        p_neg = feedback_language_model(index, negative) if negative else {}
        out = {}
        for t in candidates:
            pc = index.collection_prob(t)
            pp, pn = p_pos.get(t, 0.0), p_neg.get(t, 0.0)
            out[t] = pp * _log_plus(pp, pc) - cfg.lam * pn * _log_plus(pn, pc)
    else:
        raise ValueError(f"unknown scorer {cfg.scorer!r}")
    return {t: s for t, s in out.items() if s > 0}
