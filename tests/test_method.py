import importlib.util

import numpy as np
import pytest

from dgqe.context import SearchContext
from dgqe.method.disagreement import PoolConfig, doc_disagreement, source_share
from dgqe.method.evidence import Evidence, EvidenceConfig, merge_sources, partition
from dgqe.method.pipeline import DGQE, DGQEConfig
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


def test_doc_disagreement_is_soft_version_of_the_pool():
    dense = {"a": 3.0, "b": 2.0, "c": 1.0}
    lexical = {"b": 9.0, "a": 8.0}                       # c is missed by BM25
    u = doc_disagreement(["a", "b", "c"], dense, lexical, max_rank=1000)
    assert u[1] == 0.0 and 0 < u[0] < u[2] < 1


def test_boost_and_mirror_negatives_change_the_expansion(ctx):
    base = {"pool": {"source": "dense_topk", "max_size": 4}, "terms": {"min_df_in_pos": 1},
            "evidence": {"tau_pos": 0.5, "tau_neg": 0.5}, "output": "lexical"}
    _, plain = DGQE(ctx, DGQEConfig.from_dict(base)).run_query("q1")
    mirror = {**base, "pool": {**base["pool"], "min_rank_gap": 1, "boost": 2.0},
              "evidence": {**base["evidence"], "negatives": "mirror"}}
    ranking, diag = DGQE(ctx, DGQEConfig.from_dict(mirror)).run_query("q1")
    assert ranking and diag["pos"] == plain["pos"] and diag["ce_pairs"] >= plain["ce_pairs"]


def test_ce_scores_survive_on_disk(ctx, tmp_path):
    ctx.ce_cache_path = tmp_path / "ce.json"
    first = ctx.ce_logits("q1", ["d1", "d2"])
    ctx.save_ce_cache()
    again = SearchContext(dataset=ctx.dataset, fields=ctx.fields, ce_cache_path=ctx.ce_cache_path)
    np.testing.assert_allclose(again.ce_logits("q1", ["d1", "d2"]), first)   # no cross-encoder needed


def test_soft_mode_keeps_all_and_mirror_fills_only_negatives(ctx):
    ids, logits = ["a", "b", "c"], np.array([3.0, 0.0, -4.0])
    soft = EvidenceConfig(mode="soft", tau_neg=0.1, temperature=3.0)
    ev = partition(ids, logits, soft)
    assert ev.positive == ids and ev.weights[0] > ev.weights[1] > ev.weights[2] and not ev.negative
    ev = partition(ids, logits, soft, negatives_only=True)
    assert ev.negative == ["c"] and not ev.positive


def test_source_share_modes():
    assert source_share(PoolConfig(dense_share=0.3), 0.9) == 0.3
    cfg = PoolConfig(share_mode="disagreement", dense_share=0.5, share_slope=1.0)
    assert source_share(cfg, 0.5) == 0.5 and source_share(cfg, 0.9) == pytest.approx(0.9)
    assert source_share(cfg, 5.0) == 1.0
    cfg = PoolConfig(share_mode="judge")
    good, bad = np.array([2.0, 1.0]), np.array([-5.0, -6.0])
    assert source_share(cfg, 0.5, good, bad) > 0.9
    assert source_share(cfg, 0.5, good, good) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        source_share(cfg, 0.5)


def test_merge_sources_counts_shared_passages_twice():
    dense = Evidence(positive=["a", "b"], weights=[0.5, 0.5])
    lexical = Evidence(positive=["b", "c"], weights=[0.5, 0.5])
    ev = merge_sources(dense, lexical, 0.5)
    assert dict(zip(ev.positive, ev.weights)) == {"a": 0.25, "b": 0.5, "c": 0.25}
    assert merge_sources(dense, lexical, 1.0).positive == ["a", "b"]
    assert merge_sources(dense, Evidence(), 0.5) is dense


def test_both_sources_with_full_share_equal_one_source(ctx):
    def run(**pool):
        cfg = {"pool": {"max_size": 3, **pool}, "evidence": {"mode": "soft"},
               "terms": {"min_df_in_pos": 1, "lam": 0.0}, "selection": {"mu": 1.0}, "output": "lexical"}
        return DGQE(ctx, DGQEConfig.from_dict(cfg)).run_query("q1")
    for share, source in ((1.0, "dense_topk"), (0.0, "lexical_topk")):
        both, diag = run(source="both", dense_share=share)
        assert diag["dense_share"] == share
        assert both == pytest.approx(run(source=source)[0])
    assert run(source="both", share_mode="judge")[1]["expanded"]


def test_split_removes_near_duplicate_queries():
    spec = importlib.util.spec_from_file_location("split_queries", "scripts/split_queries.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    texts = {"a": "vitamin d", "b": "vitamin d", "c": "eggs", "d": "egg industry", "e": "tea"}
    rels = {"a": {"1"}, "b": {"2"}, "c": {"3", "4", "5", "6", "7"}, "d": {"3", "4", "5", "6"}, "e": {"3"}}
    g = mod.duplicate_groups(texts, rels, 0.8)
    assert g["a"] == g["b"] and g["c"] == g["d"] and len(set(g.values())) == 3
