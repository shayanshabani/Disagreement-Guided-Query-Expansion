"""Dense-Guided Query Expansion (DGQE) - the proposed method.

The final configuration (Algorithm 1 of report/final_report.tex) uses pool.source =
"dense_topk" (k = 10), no gate, evidence.mode = "soft" (softmax of the cross-encoder
logits, T = 3), terms.lam = 0 and MMR with n_terms = 20, alpha = 0.5. The general
pipeline below also supports the disagreement variants of the proposal (ablations).

Per query (general pipeline; report/main.tex describes all variants):

 1. First stage: lexical ranking L (RRF over lexical fields), dense ranking D,
    hybrid H = RRF(L, D).
 2. Gate: g = gate_factor(1 - RBO(L, D)); g = 0 -> no expansion.
 3. Pool: passages D ranks high but L ranks much lower (disagreement pool).
 4. Judge: cross-encoder logits on the pool only -> P (credible), N
    (distractors), U (unused). No credible evidence -> no expansion.
    Options: evidence.negatives="mirror" takes N from the opposite pool (L
    high, D low); pool.boost weights P by passage-level disagreement;
    pool.source="both" judges the top passages of both retrievers and mixes the
    two feedback sets with a fixed, disagreement-based or judge-based share.
 5. For every lexical field: score candidate terms from P against N
    (contrastive scorer), pick terms with MMR, build q' = (1-a g) q + a g e,
    and search the full index with q'.
 6. L' = RRF over expanded fields.
 7. (optional, bidirectional) mirror steps 3-4 from L to D and update the
    dense query vector with Rocchio -> D'.
 8. Output L' (lexical) or RRF(L', D or D') (hybrid).

Diagnostics (pool sizes, gate value, expansion terms, CE pairs) are returned
for analysis and for the cost/latency columns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Callable

import numpy as np

from dgqe.context import SearchContext
from dgqe.feedback.rocchio import rocchio_vector
from dgqe.feedback.term_stats import interpolate
from dgqe.method.disagreement import GateConfig, PoolConfig, build_pool, disagreement, doc_disagreement, gate_factor, source_share
from dgqe.method.evidence import Evidence, EvidenceConfig, merge_sources, partition
from dgqe.method.selection import SelectionConfig, mmr_select
from dgqe.method.term_scoring import TermScoringConfig, candidate_terms, score_terms
from dgqe.retrieval.base import Ranking, ranked_ids
from dgqe.retrieval.fusion import rrf

# (query_text, positive_passage_texts) -> candidate terms. This is where an
# LLM / diffusion-LM term proposer plugs in; terms must still be attested in P.
CandidateProvider = Callable[[str, list[str]], list[str]]


@dataclass
class DGQEConfig:
    pool: PoolConfig = field(default_factory=PoolConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    terms: TermScoringConfig = field(default_factory=TermScoringConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    alpha: float = 0.5               # interpolation weight of expansion terms
    output: str = "hybrid"           # hybrid | lexical
    context_docs: int = 30           # hybrid top-k added to the MMR co-occurrence context
    bidirectional: bool = False
    rocchio_beta: float = 0.5
    rocchio_gamma: float = 0.25

    @classmethod
    def from_dict(cls, d: dict) -> "DGQEConfig":
        d = dict(d)
        sub = {"pool": PoolConfig, "evidence": EvidenceConfig, "terms": TermScoringConfig,
               "selection": SelectionConfig, "gate": GateConfig}
        kwargs = {k: (sub[k](**d.pop(k)) if k in sub and k in d else None) for k in sub}
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return cls(**kwargs, **d)

    def to_dict(self) -> dict:
        return asdict(self)


class DGQE:
    def __init__(self, ctx: SearchContext, cfg: DGQEConfig,
                 candidate_provider: CandidateProvider | None = None):
        self.ctx = ctx
        self.cfg = cfg
        self.candidate_provider = candidate_provider

    # ------------------------------------------------------------ evidence
    def _judge(self, qid: str, pool: list[str], hybrid: Ranking,
               negatives_only: bool = False) -> tuple[Evidence, int]:
        cfg = self.cfg.evidence
        if not pool:
            return Evidence(), 0
        if cfg.judge == "none":
            return partition(pool, None, cfg), 0
        logits = self.ctx.ce_logits(qid, pool)
        anchor, extra = None, 0
        if cfg.mode == "anchor":
            top = ranked_ids(hybrid, 1)
            anchor = float(self.ctx.ce_logits(qid, top)[0])
            extra = 1
        return partition(pool, logits, cfg, anchor, negatives_only), len(pool) + extra

    def _judge_both(self, qid: str, pool: list[str], lexical: Ranking, dense: Ranking,
                    hybrid: Ranking, dis: float) -> tuple[Evidence, int, float]:
        """Judge the top passages of each retriever and merge the two feedback sets."""
        cfg = self.cfg
        d_ids, l_ids = ranked_ids(dense, cfg.pool.max_size), ranked_ids(lexical, cfg.pool.max_size)
        (ev_d, _), (ev_l, _) = self._judge(qid, d_ids, hybrid), self._judge(qid, l_ids, hybrid)
        logits: tuple = (None, None)
        if cfg.evidence.judge != "none" and d_ids and l_ids:
            logits = self.ctx.ce_logits(qid, d_ids), self.ctx.ce_logits(qid, l_ids)
        share = 1.0 if not l_ids else source_share(cfg.pool, dis, *logits,
                                                   temperature=cfg.evidence.temperature)
        pairs = 0 if cfg.evidence.judge == "none" else len(pool)
        return merge_sources(ev_d, ev_l, share), pairs, share

    # ------------------------------------------------------- lexical side
    def _expand_field(self, field_idx: int, qid: str, ev: Evidence, strength: float,
                      context: list[str]) -> tuple[Ranking, dict[str, float]]:
        index = self.ctx.fields[field_idx]
        q_terms = index.query_terms(self.ctx.dataset.queries[qid])
        external: list[str] = []
        if self.candidate_provider is not None:
            texts = [self.ctx.doc_text(d) for d in ev.positive]
            raw = self.candidate_provider(self.ctx.dataset.queries[qid], texts)
            external = [t for w in raw for t in index.analyzer.analyze(w)]
        cands = candidate_terms(index, ev.positive, q_terms, self.cfg.terms, external)
        scores = score_terms(index, cands, ev.positive, ev.weights, ev.negative, self.cfg.terms)
        chosen = mmr_select(scores, self.cfg.selection, index, context)
        if not chosen:
            return self.ctx.field_ranking(qid, field_idx), {}
        q_new = interpolate(q_terms, chosen, alpha=self.cfg.alpha * strength)
        return index.search_terms(q_new, self.ctx.depth), chosen

    # --------------------------------------------------------- dense side
    def _expand_dense(self, qid: str, lexical: Ranking, dense: Ranking, hybrid: Ranking,
                      strength: float) -> tuple[Ranking, dict]:
        pool = build_pool(self.cfg.pool, lexical, dense, hybrid, direction="lexical_to_dense")
        ev, pairs = self._judge(qid, pool, hybrid)
        info = {"pool": len(pool), "pos": len(ev.positive), "neg": len(ev.negative), "ce_pairs": pairs}
        if not ev.positive or strength == 0:
            return dense, info
        qvec = rocchio_vector(
            self.ctx.query_vector(qid), self.ctx.doc_vectors(ev.positive),
            self.ctx.doc_vectors(ev.negative) if ev.negative else None,
            np.asarray(ev.weights), alpha=1.0,
            beta=self.cfg.rocchio_beta * strength, gamma=self.cfg.rocchio_gamma * strength)
        return self.ctx.dense.search_vector(qvec, self.ctx.depth), info

    # --------------------------------------------------------------- main
    def run_query(self, qid: str) -> tuple[Ranking, dict]:
        ctx, cfg = self.ctx, self.cfg
        # 1. first stage
        lexical, dense, hybrid = ctx.lexical_ranking(qid), ctx.dense_ranking(qid), ctx.hybrid_ranking(qid)
        # 2. gate
        dis = disagreement(lexical, dense, cfg.gate.depth, cfg.gate.p)
        g = gate_factor(cfg.gate, dis)
        diag: dict = {"disagreement": round(dis, 4), "gate": round(g, 4), "ce_pairs": 0}

        new_lexical = lexical
        if g > 0:
            # 3. pool   4. judge
            pool = build_pool(cfg.pool, lexical, dense, hybrid, direction="dense_to_lexical")
            if cfg.pool.source == "both":
                ev, pairs, share = self._judge_both(qid, pool, lexical, dense, hybrid, dis)
                diag["dense_share"] = round(share, 4)
            else:
                ev, pairs = self._judge(qid, pool, hybrid)
            if cfg.evidence.negatives == "mirror":
                mirror = build_pool(replace(cfg.pool, source="disagreement"), lexical, dense, hybrid,
                                    direction="lexical_to_dense")
                mirror_ev, extra = self._judge(qid, mirror, hybrid, negatives_only=True)
                ev.negative, pairs = mirror_ev.negative, pairs + extra
            elif cfg.evidence.negatives != "pool":
                raise ValueError(f"unknown negatives source {cfg.evidence.negatives!r}")
            if cfg.pool.boost > 0 and ev.positive:
                u = doc_disagreement(ev.positive, dense, lexical, ctx.depth)
                w = [a * (1.0 + cfg.pool.boost * b) for a, b in zip(ev.weights, u)]
                ev.weights = [x / sum(w) for x in w]
            diag.update(pool=len(pool), pos=len(ev.positive), neg=len(ev.negative),
                        unc=len(ev.uncertain), ce_pairs=pairs)
            # 5. expand every lexical field   6. fuse
            if ev.positive:
                context = list(dict.fromkeys(pool + ranked_ids(hybrid, cfg.context_docs)))
                field_runs, terms = [], {}
                for i in ctx.fused:
                    f = ctx.fields[i]
                    run, chosen = self._expand_field(i, qid, ev, g, context)
                    field_runs.append(run)
                    terms[f.analyzer.normalizer.name] = [t for t in chosen]
                new_lexical = field_runs[0] if len(field_runs) == 1 else \
                    rrf(field_runs, k=ctx.rrf_k, depth=ctx.depth)
                diag["terms"] = terms
        diag["expanded"] = new_lexical is not lexical

        if cfg.output == "lexical":
            return new_lexical, diag
        # 7. optional dense-side feedback
        new_dense = dense
        if cfg.bidirectional and g > 0:
            new_dense, info = self._expand_dense(qid, lexical, dense, hybrid, g)
            diag["dense_side"] = info
            diag["ce_pairs"] += info["ce_pairs"]
        # 8. hybrid output
        return rrf([new_lexical, new_dense], k=ctx.rrf_k, depth=ctx.depth), diag
