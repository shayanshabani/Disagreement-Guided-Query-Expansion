"""Rocchio feedback in embedding space (Rocchio 1971; dense PRF as in
Li et al. 2022). q' = a*q + b*sum_i w_i p_i - c*mean(n_j), re-normalised."""

from __future__ import annotations

import numpy as np


def rocchio_vector(query_vec: np.ndarray, pos_vecs: np.ndarray | None,
                   neg_vecs: np.ndarray | None = None, pos_weights: np.ndarray | None = None,
                   alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.0) -> np.ndarray:
    q = alpha * query_vec.astype(np.float32)
    if pos_vecs is not None and len(pos_vecs):
        w = np.full(len(pos_vecs), 1.0 / len(pos_vecs)) if pos_weights is None \
            else pos_weights / pos_weights.sum()
        q = q + beta * (w[:, None] * pos_vecs).sum(axis=0)
    if neg_vecs is not None and len(neg_vecs) and gamma > 0:
        q = q - gamma * neg_vecs.mean(axis=0)
    norm = np.linalg.norm(q)
    return q / norm if norm > 0 else query_vec
