import pytest

from dgqe.method.disagreement import GateConfig, PoolConfig, build_pool, gate_factor, rbo
from dgqe.retrieval.fusion import rrf


def test_rrf_scores():
    a = {"x": 3.0, "y": 2.0}
    b = {"y": 9.0, "z": 1.0}
    fused = rrf([a, b], k=60)
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["x"] == pytest.approx(1 / 61)
    assert max(fused, key=fused.get) == "y"


def test_rbo_bounds():
    assert rbo(list("abcde"), list("abcde")) == pytest.approx(1.0)
    assert rbo(list("abcde"), list("vwxyz")) == pytest.approx(0.0)
    assert 0 < rbo(list("abcde"), list("abxyz")) < 1
    # top-weighted: agreement at the top counts more than at the bottom
    assert rbo(list("abxyz"), list("abcde")) > rbo(list("xyzab"), list("cdeab"))


def test_disagreement_pool_picks_dense_high_lexical_low():
    dense = {d: 10 - i for i, d in enumerate("abcdefgh")}
    lexical = {d: 10 - i for i, d in enumerate("bcdefgha")}   # 'a' is last lexically
    cfg = PoolConfig(source="disagreement", depth=3, min_rank_gap=5, max_size=10)
    assert build_pool(cfg, lexical, dense, hybrid={}) == ["a"]
    cfg.source = "dense_topk"
    cfg.max_size = 2
    assert build_pool(cfg, lexical, dense, hybrid={}) == ["a", "b"]


def test_gate_modes():
    assert gate_factor(GateConfig(mode="none"), 0.1) == 1.0
    assert gate_factor(GateConfig(mode="threshold", tau=0.5), 0.4) == 0.0
    assert gate_factor(GateConfig(mode="threshold", tau=0.5), 0.6) == 1.0
    assert gate_factor(GateConfig(mode="adaptive", tau=0.5), 0.25) == pytest.approx(0.5)
