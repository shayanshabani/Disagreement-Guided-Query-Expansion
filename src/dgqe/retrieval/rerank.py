"""Cross-encoder scoring (used both as the reranking baseline and as the
evidence judge inside DGQE). Counts scored pairs so cost can be reported."""

from __future__ import annotations

import numpy as np

from dgqe.retrieval.base import Ranking, ranked_ids
from dgqe.retrieval.dense import pick_device


class CrossEncoderScorer:
    def __init__(self, model_name: str, max_length: int = 384, batch_size: int = 32,
                 device: str | None = None):
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length, device=pick_device(device))
        self._identity = torch.nn.Identity()
        self.pairs_scored = 0

    @property
    def name(self) -> str:
        return f"ce[{self.model_name.split('/')[-1]}]"

    def logits(self, query: str, passages: list[str]) -> np.ndarray:
        """Raw relevance logits for (query, passage) pairs."""
        if not passages:
            return np.empty(0, dtype=np.float32)
        out = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size,
                                 activation_fn=self._identity, show_progress_bar=False)
        self.pairs_scored += len(passages)
        out = np.asarray(out, dtype=np.float32)
        return out[:, -1] if out.ndim == 2 else out

    def probabilities(self, query: str, passages: list[str]) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(query, passages)))


class PrecomputedScorer:
    """Stand-in judge for scores computed elsewhere (``cross_encoder.precomputed``).

    Every needed score must already be in the context's cross-encoder cache
    (``scripts/import_colab_outputs.py`` writes it); asking for any other pair is
    an error instead of a silent CPU run of a large model.
    """

    def __init__(self, model_name: str, cache_path=None):
        self.model_name = model_name
        self.cache_path = cache_path
        self.pairs_scored = 0

    @property
    def name(self) -> str:
        return f"ce[{self.model_name.split('/')[-1]}, precomputed]"

    def logits(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.empty(0, dtype=np.float32)
        raise RuntimeError(f"{len(passages)} pair(s) have no precomputed {self.model_name} score "
                           f"in {self.cache_path}; export them for Colab and import the scores")


def apply_rerank(ranking: Ranking, head: list[str], scores: np.ndarray) -> Ranking:
    """Replace the scores of `head` (the reranked top) with `scores`; every
    other document keeps its original order strictly below the head."""
    out: Ranking = {d: float(s) for d, s in zip(head, scores)}
    floor = float(np.min(scores)) if len(scores) else 0.0
    in_head = set(head)
    tail = [d for d in ranked_ids(ranking) if d not in in_head]
    for i, d in enumerate(tail, start=1):
        out[d] = floor - i
    return out
