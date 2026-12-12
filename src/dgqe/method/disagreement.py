"""Measuring lexical/dense disagreement and building feedback pools.

* ``rbo`` - rank-biased overlap (Webber, Moffat & Zobel 2010), extrapolated
  form for two prefix rankings of equal depth. 1 = identical, 0 = disjoint.
* ``build_pool`` - selects candidate feedback passages. The proposed source is
  the *disagreement pool*: passages ranked high by one retriever but much lower
  (or not at all) by the other. The other sources exist for ablations:
  ``dense_topk`` reproduces "dense PRF for BM25" (Jedidi & Lin 2026, CeQe).
* ``gate_factor`` - turns query-level disagreement into an expansion strength
  in [0, 1] (selective expansion, cf. Amati et al. 2004; disagreement as a
  difficulty signal, cf. Aslam & Pavlu 2007).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dgqe.retrieval.base import Ranking, rank_positions, ranked_ids


def rbo(list_a: list[str], list_b: list[str], p: float = 0.9) -> float:
    """Extrapolated RBO (Webber et al. 2010, Eq. 32) for equal-depth prefixes."""
    k = min(len(list_a), len(list_b))
    if k == 0:
        return 0.0
    seen_a, seen_b = set(), set()
    overlap, acc = 0, 0.0
    for d in range(1, k + 1):
        x, y = list_a[d - 1], list_b[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        acc += (overlap / d) * p ** d
    return (overlap / k) * p ** k + (1 - p) / p * acc


def jaccard_at_k(list_a: list[str], list_b: list[str], k: int) -> float:
    a, b = set(list_a[:k]), set(list_b[:k])
    return len(a & b) / len(a | b) if a | b else 1.0


def disagreement(lexical: Ranking, dense: Ranking, depth: int = 100, p: float = 0.9) -> float:
    return 1.0 - rbo(ranked_ids(lexical, depth), ranked_ids(dense, depth), p)


@dataclass
class PoolConfig:
    source: str = "disagreement"   # disagreement | dense_topk | lexical_topk | hybrid_topk | agreement | both
    depth: int = 20                # how deep in the *source* ranking we look
    min_rank_gap: int = 20         # rank_other(d) - rank_source(d) >= gap   (disagreement)
    max_size: int = 10             # at most this many passages go to the judge
    boost: float = 0.0             # > 0: weight feedback passage d by 1 + boost * doc_disagreement(d)
    # source "both": top max_size passages of each retriever, P = share * dense + (1 - share) * lexical
    share_mode: str = "fixed"      # fixed | disagreement | judge (see source_share)
    dense_share: float = 0.5       # share of the dense side; for "disagreement" the value at delta = 0.5
    share_slope: float = 0.0       # "disagreement": share = dense_share + share_slope * (delta - 0.5)


def _gap_pool(primary: Ranking, other: Ranking, cfg: PoolConfig) -> list[str]:
    other_pos = rank_positions(other)
    miss = math.inf
    pool = []
    for r, d in enumerate(ranked_ids(primary, cfg.depth), start=1):
        if other_pos.get(d, miss) - r >= cfg.min_rank_gap:
            pool.append(d)
    return pool[: cfg.max_size]


def build_pool(cfg: PoolConfig, lexical: Ranking, dense: Ranking, hybrid: Ranking,
               direction: str = "dense_to_lexical") -> list[str]:
    """Return candidate feedback doc ids (ordered by the source ranking).

    direction="dense_to_lexical": evidence the dense side found and BM25 missed
    (used to expand the lexical query). "lexical_to_dense" is the mirror image
    used by the bidirectional variant to update the dense query.
    """
    primary, other = (dense, lexical) if direction == "dense_to_lexical" else (lexical, dense)
    src = cfg.source
    if src == "disagreement":
        return _gap_pool(primary, other, cfg)
    if src == "dense_topk":
        return ranked_ids(dense, cfg.max_size)
    if src == "lexical_topk":
        return ranked_ids(lexical, cfg.max_size)
    if src == "hybrid_topk":
        return ranked_ids(hybrid, cfg.max_size)
    if src == "both":
        return list(dict.fromkeys(ranked_ids(dense, cfg.max_size) + ranked_ids(lexical, cfg.max_size)))
    if src == "agreement":
        other_pos = rank_positions(other)
        both = [d for d in ranked_ids(primary, cfg.depth) if other_pos.get(d, math.inf) <= cfg.depth]
        return both[: cfg.max_size]
    raise ValueError(f"unknown pool source {src!r}")


def source_share(cfg: PoolConfig, dis: float, dense_logits: np.ndarray | None = None,
                 lexical_logits: np.ndarray | None = None, temperature: float = 1.0) -> float:
    """Share of the dense passages in the two-source feedback model, in [0, 1].

    fixed         the same share for every query
    disagreement  moves linearly with the query-level disagreement delta = 1 - RBO
    judge         Z_D / (Z_D + Z_L) with Z = sum exp(logit / temperature): the side
                  whose passages the cross-encoder finds more relevant counts more

    The share only matters where the retrievers disagree: if both return the
    same passages, every share gives nearly the same feedback model.
    """
    if cfg.share_mode == "fixed":
        return cfg.dense_share
    if cfg.share_mode == "disagreement":
        return min(1.0, max(0.0, cfg.dense_share + cfg.share_slope * (dis - 0.5)))
    if cfg.share_mode == "judge":
        if dense_logits is None or lexical_logits is None:
            raise ValueError("share_mode 'judge' needs the cross-encoder judge")
        top = max(dense_logits.max(), lexical_logits.max())
        z_d, z_l = (float(np.exp((x - top) / temperature).sum()) for x in (dense_logits, lexical_logits))
        return z_d / (z_d + z_l)
    raise ValueError(f"unknown share mode {cfg.share_mode!r}")


def doc_disagreement(doc_ids: list[str], source: Ranking, other: Ranking,
                     max_rank: int = 1000) -> list[float]:
    """Passage-level disagreement in [0, 1]: log(rank_other / rank_source) / log(max_rank).

    0 = the other retriever ranks the passage at least as high; 1 = top-ranked
    by the source and missed by the other (missing counts as rank max_rank).
    This is the soft version of the disagreement pool: passages on which the
    retrievers agree stay in the feedback set, but count less.
    """
    src, oth = rank_positions(source), rank_positions(other)
    out = []
    for d in doc_ids:
        a, b = min(src.get(d, max_rank), max_rank), min(oth.get(d, max_rank), max_rank)
        out.append(max(0.0, math.log(b / a) / math.log(max_rank)))
    return out


@dataclass
class GateConfig:
    mode: str = "none"      # none | threshold | adaptive
    depth: int = 100        # RBO depth
    p: float = 0.9          # RBO persistence
    tau: float = 0.5        # threshold, or saturation point for "adaptive"
    invert: bool = False    # True: expand *more* when retrievers agree


def gate_factor(cfg: GateConfig, dis: float) -> float:
    """Map query-level disagreement (1 - RBO) to an expansion strength in [0, 1]."""
    signal = 1.0 - dis if cfg.invert else dis
    if cfg.mode == "none":
        return 1.0
    if cfg.mode == "threshold":
        return 1.0 if signal >= cfg.tau else 0.0
    if cfg.mode == "adaptive":
        return min(1.0, signal / cfg.tau) if cfg.tau > 0 else 1.0
    raise ValueError(f"unknown gate mode {cfg.mode!r}")
