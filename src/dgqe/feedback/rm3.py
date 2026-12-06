"""RM3 pseudo-relevance feedback (Lavrenko & Croft 2001; Abdul-Jaleel et al. 2004).

RM1 estimates p(t|R) ~ sum_{d in F} p(t|d) p(q|d); RM3 interpolates it with the
original query. As in Anserini, the retrieval score stands in for p(q|d).
"""

from __future__ import annotations

from dgqe.feedback.term_stats import feedback_language_model, interpolate
from dgqe.retrieval.base import Ranking, ranked_ids
from dgqe.retrieval.bm25 import BM25Index


def rm3_query(index: BM25Index, query_terms: dict[str, float], ranking: Ranking,
              fb_docs: int = 10, fb_terms: int = 10, orig_weight: float = 0.5) -> dict[str, float]:
    docs = ranked_ids(ranking, fb_docs)
    if not docs:
        return dict(query_terms)
    weights = [max(ranking[d], 0.0) for d in docs]
    rm1 = feedback_language_model(index, docs, weights)
    top = dict(sorted(rm1.items(), key=lambda kv: -kv[1])[:fb_terms])
    return interpolate(query_terms, top, alpha=1.0 - orig_weight)
