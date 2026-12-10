"""Pilot ("oracle") analysis that tests the premise of the method.

For each relevant document: is it retrieved in the top-k by lexical only,
dense only, both, or neither? If "dense only" is a sizeable share, dense
retrieval holds evidence that BM25 misses - the motivation for DGQE. Also
reports how many relevant docs land in the disagreement pool, and whether
query-level disagreement (1 - RBO) correlates with the dense-minus-lexical
effectiveness gap (the premise of the gate).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from dgqe.context import SearchContext
from dgqe.evaluation.metrics import query_metric
from dgqe.method.disagreement import PoolConfig, build_pool, disagreement
from dgqe.retrieval.base import ranked_ids


def oracle_buckets(ctx: SearchContext, ks: tuple[int, ...] = (10, 100),
                   pool_cfg: PoolConfig | None = None) -> dict:
    pool_cfg = pool_cfg or PoolConfig()
    out: dict = {}
    for k in ks:
        counts = {"both": 0, "lexical_only": 0, "dense_only": 0, "neither": 0}
        for qid, rels in ctx.dataset.qrels.items():
            lex = set(ranked_ids(ctx.lexical_ranking(qid), k))
            den = set(ranked_ids(ctx.dense_ranking(qid), k))
            for d in rels:
                key = ("both" if d in lex and d in den else "lexical_only" if d in lex
                       else "dense_only" if d in den else "neither")
                counts[key] += 1
        total = sum(counts.values()) or 1
        out[f"@{k}"] = {key: {"n": n, "share": round(n / total, 4)} for key, n in counts.items()}

    pooled = relevant_in_pool = queries_hit = 0
    dis, gap = [], []
    for qid, rels in ctx.dataset.qrels.items():
        lex, den, hyb = ctx.lexical_ranking(qid), ctx.dense_ranking(qid), ctx.hybrid_ranking(qid)
        pool = build_pool(pool_cfg, lex, den, hyb)
        hits = sum(d in rels for d in pool)
        pooled += len(pool)
        relevant_in_pool += hits
        queries_hit += hits > 0
        dis.append(disagreement(lex, den))
        gap.append(query_metric("ndcg@10", den, rels) - query_metric("ndcg@10", lex, rels))
    n_q = max(1, len(ctx.dataset.qrels))
    rho, pval = spearmanr(dis, gap) if len(set(dis)) > 1 else (float("nan"), float("nan"))
    out["disagreement_pool"] = {
        "mean_pool_size": round(pooled / n_q, 2),
        "precision_of_pool": round(relevant_in_pool / max(1, pooled), 4),
        "queries_with_relevant_in_pool": queries_hit,
        "queries": n_q,
    }
    out["disagreement_vs_gap"] = {
        "mean_disagreement": round(float(np.mean(dis)), 4),
        "spearman_rho(1-RBO, nDCG_dense - nDCG_lex)": round(float(rho), 4),
        "p_value": round(float(pval), 4),
    }
    return out
