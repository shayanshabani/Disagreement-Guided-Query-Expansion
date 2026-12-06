"""Rank fusion: Reciprocal Rank Fusion (Cormack et al. 2009) and CombSUM."""

from __future__ import annotations

from dgqe.retrieval.base import Ranking, ranked_ids


def rrf(rankings: list[Ranking], k: int = 60, depth: int | None = None,
        weights: list[float] | None = None) -> Ranking:
    """score(d) = sum_i w_i / (k + rank_i(d)), ranks are 1-based."""
    weights = weights or [1.0] * len(rankings)
    fused: Ranking = {}
    for w, ranking in zip(weights, rankings):
        for r, d in enumerate(ranked_ids(ranking, depth), start=1):
            fused[d] = fused.get(d, 0.0) + w / (k + r)
    return fused


def comb_sum(rankings: list[Ranking], weights: list[float] | None = None) -> Ranking:
    """Min-max normalised CombSUM (Fox & Shaw 1994)."""
    weights = weights or [1.0] * len(rankings)
    fused: Ranking = {}
    for w, ranking in zip(weights, rankings):
        if not ranking:
            continue
        lo, hi = min(ranking.values()), max(ranking.values())
        span = hi - lo or 1.0
        for d, s in ranking.items():
            fused[d] = fused.get(d, 0.0) + w * (s - lo) / span
    return fused
