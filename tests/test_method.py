import numpy as np

from dgqe.method.evidence import EvidenceConfig, partition
from dgqe.method.selection import SelectionConfig, char_jaccard, mmr_select
from dgqe.method.term_scoring import TermScoringConfig, candidate_terms, score_terms


def test_partition_modes():
    ids = ["a", "b", "c"]
    logits = np.array([3.0, 0.0, -4.0])
    ev = partition(ids, logits, EvidenceConfig(mode="absolute", tau_pos=0.5, tau_neg=0.1))
    assert (ev.positive, ev.uncertain, ev.negative) == (["a", "b"], [], ["c"])
    assert abs(sum(ev.weights) - 1) < 1e-9 and ev.weights[0] > ev.weights[1]
    ev = partition(ids, logits, EvidenceConfig(mode="anchor", delta_pos=1, delta_neg=4), anchor_logit=3.5)
    assert (ev.positive, ev.uncertain, ev.negative) == (["a"], ["b"], ["c"])
    ev = partition(ids, None, EvidenceConfig(judge="none"))
    assert ev.positive == ids and ev.weights == [1 / 3] * 3


def test_candidates_exclude_query_terms_and_require_attestation(ctx):
    idx = ctx.fields[0]
    cfg = TermScoringConfig(min_df_in_pos=1)
    cands = candidate_terms(idx, ["d2", "d7"], {"calcium"}, cfg, external=["cholecalciferol", "unicorn"])
    assert "calcium" not in cands and "cholecalciferol" in cands and "unicorn" not in cands


def test_negative_evidence_lowers_score(ctx):
    idx = ctx.fields[0]
    cfg = TermScoringConfig(min_df_in_pos=1, lam=0.0)
    cands = candidate_terms(idx, ["d1", "d6"], {"vitamin"}, cfg)
    no_neg = score_terms(idx, cands, ["d1", "d6"], [0.5, 0.5], ["d6"], cfg)
    cfg.lam = 1.0
    with_neg = score_terms(idx, cands, ["d1", "d6"], [0.5, 0.5], ["d6"], cfg)
    assert with_neg.get("osteoporosis", 0) < no_neg["osteoporosis"]
    cfg.scorer = "proposal"
    assert score_terms(idx, cands, ["d1", "d6"], [0.5, 0.5], ["d6"], cfg)   # Eq. (1) runs


def test_mmr_prefers_diverse_terms():
    scores = {"fracture": 1.0, "fractures": 0.99, "calcium": 0.8}
    plain = mmr_select(scores, SelectionConfig(n_terms=2, mu=1.0))
    diverse = mmr_select(scores, SelectionConfig(n_terms=2, mu=0.5, cooc_weight=0.0))
    assert set(plain) == {"fracture", "fractures"}
    assert set(diverse) == {"fracture", "calcium"}
    assert char_jaccard("kitap", "kitaplar") > char_jaccard("kitap", "masa")
