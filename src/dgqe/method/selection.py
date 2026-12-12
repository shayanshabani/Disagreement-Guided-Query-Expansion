"""MMR term selection (Carbonell & Goldstein 1998) for expansion terms.

  next = argmax_t  mu * S~(t) - (1 - mu) * max_{s in selected} sim(t, s)

S~ is the score normalised to [0, 1]. Term similarity is language independent:
    sim = a * cooc_cosine(t, s) + (1 - a) * char_trigram_jaccard(t, s)
Co-occurrence is computed over a context set of passages (feedback pool plus
the top hybrid results); character trigrams catch morphological variants
("kitap"/"kitaplar", "retriev"/"retrieval") without a lemmatiser.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from dgqe.retrieval.bm25 import BM25Index


@dataclass
class SelectionConfig:
    n_terms: int = 10
    mu: float = 0.7               # 1.0 = plain top-k by score
    cooc_weight: float = 0.5      # a in the similarity mix


@lru_cache(maxsize=200_000)
def char_ngrams(term: str, n: int = 3) -> frozenset[str]:
    t = f"_{term}_"
    return frozenset(t[i : i + n] for i in range(max(1, len(t) - n + 1)))


def char_jaccard(a: str, b: str) -> float:
    x, y = char_ngrams(a), char_ngrams(b)
    return len(x & y) / len(x | y) if x | y else 0.0


def occurrence_sets(index: BM25Index, terms: set[str], context_docs: list[str]) -> dict[str, set[int]]:
    occ: dict[str, set[int]] = {t: set() for t in terms}
    for i, d in enumerate(context_docs):
        for t in index.doc_term_counts(index.doc_pos[d]):
            if t in occ:
                occ[t].add(i)
    return occ


def mmr_select(scores: dict[str, float], cfg: SelectionConfig, index: BM25Index | None = None,
               context_docs: list[str] | None = None) -> dict[str, float]:
    if not scores:
        return {}
    top = max(scores.values())
    norm = {t: s / top for t, s in scores.items()}
    if cfg.mu >= 1.0:
        best = sorted(norm, key=lambda t: (-norm[t], t))[: cfg.n_terms]
        return {t: scores[t] for t in best}

    occ = occurrence_sets(index, set(scores), context_docs) if index and context_docs else {}

    def sim(a: str, b: str) -> float:
        co = 0.0
        if occ and occ[a] and occ[b]:
            co = len(occ[a] & occ[b]) / math.sqrt(len(occ[a]) * len(occ[b]))
        return cfg.cooc_weight * co + (1 - cfg.cooc_weight) * char_jaccard(a, b)

    selected: list[str] = []
    remaining = sorted(norm)
    redundancy = dict.fromkeys(remaining, 0.0)      # max similarity to the selected terms so far
    while remaining and len(selected) < cfg.n_terms:
        nxt = max(remaining, key=lambda t: cfg.mu * norm[t] - (1 - cfg.mu) * redundancy[t])
        selected.append(nxt)
        remaining.remove(nxt)
        for t in remaining:
            redundancy[t] = max(redundancy[t], sim(t, nxt))
    return {t: scores[t] for t in selected}
