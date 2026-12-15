"""Every registered system runs end to end on the toy context."""

import pytest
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


def test_file_generator_replays_colab_outputs(ctx, tmp_path):
    import json

    from dgqe.generation.base import PROMPTS
    from dgqe.generation.file_generator import FileGenerator

    path = tmp_path / "pseudo_docs.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for q, text in ctx.dataset.queries.items():
            p = PROMPTS["en"]["passage"].format(q=text)
            fh.write(json.dumps({"prompt": p, "outputs": [f"{text} one", f"{text} two"]}) + "\n")
    gen = FileGenerator(path)
    p = PROMPTS["en"]["passage"].format(q=next(iter(ctx.dataset.queries.values())))
    assert gen.generate([p, p])[1].endswith("two")
    with pytest.raises(IndexError):
        gen.generate([p] * 3)
    ctx.generator = gen
    for spec in ({"type": "query2doc", "repeat": 5}, {"type": "hyde", "n_docs": 2}):
        ranking, _ = build_system(spec, ctx)("q1")
        assert ranking


def test_precomputed_judge_only_reads_the_cache(ctx):
    from dgqe.retrieval.rerank import PrecomputedScorer

    ctx.cross_encoder = PrecomputedScorer("some/judge")
    for k in [k for k in ctx._cache if k[0] == "ce"]:
        del ctx._cache[k]
    docs = ctx.dataset.doc_ids[:2]
    with pytest.raises(RuntimeError):
        ctx.ce_logits("q1", docs)
    for d in docs:
        ctx._cache[("ce", "q1", d)] = 1.5
    assert list(ctx.ce_logits("q1", docs)) == [1.5, 1.5]
