"""Term statistics over a set of feedback documents (shared by RM3 and DGQE)."""

from __future__ import annotations

from dgqe.retrieval.bm25 import BM25Index


def feedback_language_model(index: BM25Index, doc_ids: list[str],
                            doc_weights: list[float] | None = None) -> dict[str, float]:
    """p(t | theta_F) = sum_d w_d * tf(t, d) / |d|   with sum_d w_d = 1."""
    if not doc_ids:
        return {}
    if doc_weights is None:
        doc_weights = [1.0] * len(doc_ids)
    total = sum(doc_weights) or 1.0
    model: dict[str, float] = {}
    for d, w in zip(doc_ids, doc_weights):
        i = index.doc_pos[d]
        dl = index.doc_len[i] or 1.0
        for t, c in index.doc_term_counts(i).items():
            model[t] = model.get(t, 0.0) + (w / total) * c / dl
    return model


def document_frequency(index: BM25Index, doc_ids: list[str]) -> dict[str, int]:
    """In how many of the given documents each term occurs."""
    df: dict[str, int] = {}
    for d in doc_ids:
        for t in index.doc_term_counts(index.doc_pos[d]):
            df[t] = df.get(t, 0) + 1
    return df


def normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    return {t: w / total for t, w in weights.items()} if total > 0 else {}


def interpolate(original: dict[str, float], expansion: dict[str, float],
                alpha: float) -> dict[str, float]:
    """q' = (1 - alpha) * q + alpha * e, both normalised to sum to one."""
    q, e = normalize(original), normalize(expansion)
    if alpha <= 0 or not e:
        return q
    out = {t: (1 - alpha) * w for t, w in q.items()}
    for t, w in e.items():
        out[t] = out.get(t, 0.0) + alpha * w
    return out
