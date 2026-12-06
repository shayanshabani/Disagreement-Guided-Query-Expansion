"""Per-query effectiveness metrics (trec_eval conventions).

Metric names: ndcg@k, mrr@k, recall@k, p@k, map (AP over the full ranking).
nDCG uses linear gains (rel) and log2 discounts, as pytrec_eval / BEIR do.
Queries with judgments but no ranking score 0.
"""

from __future__ import annotations

import math

import numpy as np

from dgqe.retrieval.base import Ranking, Run, ranked_ids

Qrels = dict[str, dict[str, int]]


def _parse(name: str) -> tuple[str, int | None]:
    if "@" in name:
        m, k = name.split("@")
        return m, int(k)
    return name, None


def query_metric(name: str, ranking: Ranking, rels: dict[str, int]) -> float:
    m, k = _parse(name)
    docs = ranked_ids(ranking, k)
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        return 0.0
    if m == "ndcg":
        dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(docs))
        ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
        return dcg / idcg if idcg > 0 else 0.0
    if m == "mrr":
        return next((1.0 / (i + 1) for i, d in enumerate(docs) if d in relevant), 0.0)
    if m == "recall":
        return len(relevant.intersection(docs)) / len(relevant)
    if m == "p":
        return len(relevant.intersection(docs)) / k
    if m == "map":
        hits, total = 0, 0.0
        for i, d in enumerate(docs):
            if d in relevant:
                hits += 1
                total += hits / (i + 1)
        return total / len(relevant)
    raise ValueError(f"unknown metric {name!r}")


def evaluate(run: Run, qrels: Qrels, metrics: list[str]) -> dict[str, dict[str, float]]:
    """Return {metric: {qid: value}} over all judged queries."""
    return {m: {q: query_metric(m, run.get(q, {}), qrels[q]) for q in qrels} for m in metrics}


def mean(per_query: dict[str, float]) -> float:
    return float(np.mean(list(per_query.values()))) if per_query else 0.0
