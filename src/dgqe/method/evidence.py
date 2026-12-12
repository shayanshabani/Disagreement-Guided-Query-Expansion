"""Partition judged passages into credible feedback P, distractors N, and an
unused uncertain middle U, from cross-encoder logits.

Cross-encoder scores are not calibrated across queries, so besides absolute
probability thresholds we offer an *anchor* mode: thresholds are relative to
the logit of the query's top hybrid-ranked passage (one extra CE call). The
*soft* mode has no cut-off for P: every pooled passage is feedback and the judge
only sets its weight (softmax of the logits at `temperature`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EvidenceConfig:
    judge: str = "cross_encoder"   # cross_encoder | none (accept the whole pool, uniform weights)
    mode: str = "absolute"         # absolute | anchor | soft (keep the whole pool, weighted by the judge)
    tau_pos: float = 0.5           # absolute: P if sigmoid(logit) >= tau_pos
    tau_neg: float = 0.1           # absolute: N if sigmoid(logit) <= tau_neg
    delta_pos: float = 1.0         # anchor: P if logit >= anchor - delta_pos
    delta_neg: float = 4.0         # anchor: N if logit <= anchor - delta_neg
    temperature: float = 1.0       # softmax temperature for P weights
    negatives: str = "pool"        # pool: rejected pool passages | mirror: rejected passages that
                                   # BM25 ranks high and the dense retriever does not (its distractors)


@dataclass
class Evidence:
    positive: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)     # softmax over P, sums to 1
    negative: list[str] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = (x - x.max()) / max(temperature, 1e-6)
    e = np.exp(z)
    return e / e.sum()


def partition(doc_ids: list[str], logits: np.ndarray | None, cfg: EvidenceConfig,
              anchor_logit: float | None = None, negatives_only: bool = False) -> Evidence:
    """Split doc_ids into P / N / U. negatives_only=True never fills P; it is used
    for the mirror pool, whose passages may only serve as distractors."""
    if not doc_ids:
        return Evidence()
    if cfg.judge == "none" or logits is None:
        n = len(doc_ids)
        return Evidence(positive=list(doc_ids), weights=[1.0 / n] * n)

    if cfg.mode in ("absolute", "soft"):
        probs = 1.0 / (1.0 + np.exp(-logits))
        is_pos, is_neg = probs >= cfg.tau_pos, probs <= cfg.tau_neg
        if cfg.mode == "soft":
            is_pos = np.ones(len(doc_ids), dtype=bool)
    elif cfg.mode == "anchor":
        if anchor_logit is None:
            raise ValueError("anchor mode needs anchor_logit")
        is_pos = logits >= anchor_logit - cfg.delta_pos
        is_neg = logits <= anchor_logit - cfg.delta_neg
    else:
        raise ValueError(f"unknown evidence mode {cfg.mode!r}")

    if negatives_only:
        is_pos = np.zeros(len(doc_ids), dtype=bool)

    ev = Evidence()
    pos_logits = []
    for d, s, p, n in zip(doc_ids, logits, is_pos, is_neg):
        if p:
            ev.positive.append(d)
            pos_logits.append(s)
        elif n:
            ev.negative.append(d)
        else:
            ev.uncertain.append(d)
    if ev.positive:
        ev.weights = softmax(np.asarray(pos_logits), cfg.temperature).tolist()
    return ev


def merge_sources(dense: Evidence, lexical: Evidence, dense_share: float) -> Evidence:
    """Two-source feedback: w_d = share * w_dense(d) + (1 - share) * w_lexical(d).

    A passage found by both retrievers gets weight from both. If one side has no
    feedback, the other side is used alone."""
    if not dense.positive or not lexical.positive:
        return dense if dense.positive else lexical
    w: dict[str, float] = {}
    for ev, share in ((dense, dense_share), (lexical, 1.0 - dense_share)):
        for d, x in zip(ev.positive, ev.weights):
            w[d] = w.get(d, 0.0) + share * x
    w = {d: x for d, x in w.items() if x > 0}
    return Evidence(positive=list(w), weights=list(w.values()),
                    negative=list(dict.fromkeys(dense.negative + lexical.negative)),
                    uncertain=list(dict.fromkeys(dense.uncertain + lexical.uncertain)))
