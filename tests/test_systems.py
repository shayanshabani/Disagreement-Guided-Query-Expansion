"""Every registered system runs end to end on the toy context."""

import yaml

from dgqe.analysis import oracle_buckets
from dgqe.baselines.registry import build_system
from dgqe.evaluation.metrics import evaluate, mean
from dgqe.method.pipeline import DGQE, DGQEConfig


def smoke_specs():
    with open("configs/scifact_smoke.yaml") as fh:
        return yaml.safe_load(fh)["systems"]


def test_all_configured_systems_run(ctx):
    for spec in smoke_specs():
        system = build_system(spec, ctx)
        run = {}
        for qid in ctx.dataset.queries:
            ranking, diag = system(qid)
            assert ranking, f"{spec['name']} returned an empty ranking"
            assert isinstance(diag, dict)
            run[qid] = ranking
        score = mean(evaluate(run, ctx.dataset.qrels, ["ndcg@10"])["ndcg@10"])
        assert 0.0 <= score <= 1.0


def test_dgqe_expands_and_reports(ctx):
    cfg = DGQEConfig.from_dict({"pool": {"source": "dense_topk", "max_size": 4},
                                "evidence": {"tau_pos": 0.5, "tau_neg": 0.05},
                                "terms": {"min_df_in_pos": 1}, "output": "lexical"})
    ranking, diag = DGQE(ctx, cfg).run_query("q1")
    assert diag["ce_pairs"] == 4 and diag["pos"] >= 1
    assert diag["expanded"] and any(diag["terms"].values())
    assert ranking != ctx.lexical_ranking("q1")


def test_gate_can_switch_expansion_off(ctx):
    cfg = DGQEConfig.from_dict({"gate": {"mode": "threshold", "tau": 1.01}})
    _, diag = DGQE(ctx, cfg).run_query("q1")
    assert diag["gate"] == 0 and not diag["expanded"] and diag["ce_pairs"] == 0


def test_oracle_analysis_runs(ctx):
    out = oracle_buckets(ctx, ks=(3,))
    shares = out["@3"]
    assert sum(v["n"] for v in shares.values()) == 5     # 5 relevant docs in toy qrels


def test_unfused_fields_are_searchable_but_not_fused(ctx):
    ctx.fuse_ids = [0]                                   # only surface is fused
    assert ctx.lexical_ranking("q1") == ctx.field_ranking("q1", 0)
    run, _ = build_system({"type": "bm25", "field": "prefix5"}, ctx)("q1")
    assert run == ctx.field_ranking("q1", 1)
    both, _ = build_system({"type": "lexical_rrf", "fields": ["surface", "prefix5"]}, ctx)("q1")
    assert set(both) == set(ctx.field_ranking("q1", 0)) | set(ctx.field_ranking("q1", 1))
