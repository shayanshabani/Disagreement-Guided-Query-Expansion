"""Partition judged passages into credible feedback P, distractors N, and an
unused uncertain middle U, from cross-encoder logits.

Cross-encoder scores are not calibrated across queries, so besides absolute
probability thresholds we offer an *anchor* mode: thresholds are relative to
the logit of the query's top hybrid-ranked passage (one extra CE call).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EvidenceConfig:
    judge: str = "cross_encoder"   # cross_encoder | none (accept the whole pool, uniform weights)
    mode: str = "absolute"         # absolute | anchor
    tau_pos: float = 0.5           # absolute: P if sigmoid(logit) >= tau_pos
    tau_neg: float = 0.1           # absolute: N if sigmoid(logit) <= tau_neg
    delta_pos: float = 1.0         # anchor: P if logit >= anchor - delta_pos
    delta_neg: float = 4.0         # anchor: N if logit <= anchor - delta_neg
    temperature: float = 1.0       # softmax temperature for P weights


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
              anchor_logit: float | None = None) -> Evidence:
    if not doc_ids:
        return Evidence()
    if cfg.judge == "none" or logits is None:
        n = len(doc_ids)
        return Evidence(positive=list(doc_ids), weights=[1.0 / n] * n)

    if cfg.mode == "absolute":
        probs = 1.0 / (1.0 + np.exp(-logits))
        is_pos, is_neg = probs >= cfg.tau_pos, probs <= cfg.tau_neg
    elif cfg.mode == "anchor":
        if anchor_logit is None:
            raise ValueError("anchor mode needs anchor_logit")
        is_pos = logits >= anchor_logit - cfg.delta_pos
        is_neg = logits <= anchor_logit - cfg.delta_neg
    else:
        raise ValueError(f"unknown evidence mode {cfg.mode!r}")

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
