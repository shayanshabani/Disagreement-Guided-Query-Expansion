"""Shared types and ranking helpers.

A *ranking* for one query is ``dict[doc_id, score]``; a *run* maps
``query_id -> ranking`` (the same shape pytrec_eval / TREC tools use).
"""

from __future__ import annotations

import numpy as np

Ranking = dict[str, float]
Run = dict[str, Ranking]


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, sorted descending (ties by index)."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.lexsort((part, -scores[part]))]


def ranked_ids(ranking: Ranking, k: int | None = None) -> list[str]:
    """Doc ids sorted by score (desc), ties broken by id for determinism."""
    ids = sorted(ranking, key=lambda d: (-ranking[d], d))
    return ids if k is None else ids[:k]


def rank_positions(ranking: Ranking) -> dict[str, int]:
    """1-based rank of every doc in the ranking."""
    return {d: i + 1 for i, d in enumerate(ranked_ids(ranking))}


def truncate(ranking: Ranking, k: int) -> Ranking:
    return {d: ranking[d] for d in ranked_ids(ranking, k)}
