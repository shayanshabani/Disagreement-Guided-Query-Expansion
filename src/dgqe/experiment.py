"""Config-driven experiment runner.

    config (YAML) -> SearchContext -> every system -> runs, metrics,
    robustness, significance, diagnostics -> <output_dir>/

Latency note: first-stage retrieval is computed once for all queries and
timed separately; each system's time is what it adds on top. Cross-encoder
scores are cached across systems (and on disk across runs), so *ce_pairs* (pairs a system needs) is the
fair cost measure, not wall-clock alone.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import yaml

from dgqe.baselines.registry import build_system, needs
from dgqe.context import SearchContext
from dgqe.data.loaders import load_beir_dataset
from dgqe.evaluation.metrics import evaluate, mean
from dgqe.evaluation.robustness import robustness_index, win_tie_loss
from dgqe.evaluation.significance import holm_correction, paired_randomization_test
from dgqe.retrieval.base import Run
from dgqe.retrieval.bm25 import BM25Index
from dgqe.text.normalizers import build_analyzer
from dgqe.utils.io import write_json, write_trec_run

log = logging.getLogger("dgqe")


def load_config(path: str | Path) -> dict:
    """Load a YAML config. `systems_from: other.yaml` reuses that file's system
    list; `extra_systems` are appended to it."""
    with Path(path).open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if "systems_from" in cfg:
        base = load_config(Path(path).parent / Path(cfg["systems_from"]).name)
        cfg["systems"] = base["systems"] + cfg.get("systems", [])
    cfg["systems"] = cfg.get("systems", []) + cfg.pop("extra_systems", [])
    return cfg


def ce_cache_file(cfg: dict, ds) -> Path:
    """Cache file for cross-encoder logits: one per collection text, judge and max_length."""
    cc = cfg["cross_encoder"]
    digest = hashlib.md5("|".join([cc["model"], str(cc.get("max_length", 384)), str(len(ds.doc_ids)),
                                   ds.doc_texts[0][:300], ds.doc_texts[-1][:300]])
                         .encode()).hexdigest()[:12]
    return Path(cfg.get("cache_dir", "cache")) / f"ce_{ds.name}_{digest}.json"


def build_context(cfg: dict, required: set[str] | None = None) -> SearchContext:
    """Build only the resources the selected systems need."""
    required = required if required is not None else {"dense", "cross_encoder", "generator"}
    dcfg = cfg["dataset"]
    lang = dcfg.get("language", "en")
    ds = load_beir_dataset(dcfg["path"], split=dcfg.get("split", "test"), language=lang,
                           use_title=dcfg.get("use_title", True))
    ds = ds.subset_queries(dcfg.get("max_queries"), seed=dcfg.get("seed", 13))
    log.info("dataset %s: %d docs, %d queries", ds.name, ds.num_docs, len(ds.queries))

    fields, fuse_ids = [], []
    for fspec in cfg.get("lexical_fields", [{"kind": "surface"}]):
        fspec = dict(fspec)
        if fspec.pop("fuse", True):
            fuse_ids.append(len(fields))
        bm25 = {k: fspec.pop(k) for k in ("k1", "b") if k in fspec}
        analyzer = build_analyzer(fspec.pop("kind"), language=lang, **fspec)
        t0 = time.perf_counter()
        fields.append(BM25Index(analyzer, **bm25).build(ds.doc_ids, ds.doc_texts))
        if hasattr(analyzer.normalizer, "save"):       # persist morphological analyses
            analyzer.normalizer.save()
        log.info("indexed %s in %.1fs (|V|=%d)", fields[-1].name, time.perf_counter() - t0,
                 len(fields[-1].vocab))

    ctx = SearchContext(dataset=ds, fields=fields, fuse_ids=fuse_ids, depth=cfg.get("depth", 1000),
                        rrf_k=cfg.get("rrf_k", 60),
                        ce_cache_path=ce_cache_file(cfg, ds) if cfg.get("cross_encoder") else None)
    cache_dir = cfg.get("cache_dir", "cache")
    if "dense" in required and cfg.get("dense"):
        from dgqe.retrieval.dense import DenseRetriever

        dc = dict(cfg["dense"])
        ctx.dense = DenseRetriever(dc.pop("model"), cache_dir=cache_dir, **dc)
        ctx.dense.index(ds.doc_ids, ds.doc_texts, cache_key=ds.name)
    if "cross_encoder" in required and cfg.get("cross_encoder"):
        from dgqe.retrieval.rerank import CrossEncoderScorer, PrecomputedScorer

        cc = dict(cfg["cross_encoder"])
        if cc.pop("precomputed", False):       # scores come only from the cache (Colab)
            ctx.cross_encoder = PrecomputedScorer(cc["model"], ctx.ce_cache_path)
        else:
            ctx.cross_encoder = CrossEncoderScorer(cc.pop("model"), **cc)
    if "generator" in required and cfg.get("generator"):
        gc = dict(cfg["generator"])
        if "file" in gc:                       # texts generated elsewhere (Colab)
            from dgqe.generation.file_generator import FileGenerator

            ctx.generator = FileGenerator(gc.pop("file"), name=gc.get("model"))
        else:
            from dgqe.generation.hf_causal import HFCausalGenerator

            ctx.generator = HFCausalGenerator(gc.pop("model"), **gc)
    return ctx


def _warm_first_stage(ctx: SearchContext) -> float:
    t0 = time.perf_counter()
    for q in ctx.dataset.queries:
        ctx.lexical_ranking(q)
        if ctx.dense is not None:
            ctx.hybrid_ranking(q)
    return 1000 * (time.perf_counter() - t0) / max(1, len(ctx.dataset.queries))


def run_experiment(cfg: dict, only: list[str] | None = None) -> dict:
    specs = [s for s in cfg["systems"] if not only or s["name"] in only]
    required = set().union(*(needs(s) for s in specs)) if specs else set()
    ctx = build_context(cfg, required)
    out_dir = Path(cfg.get("output_dir", f"runs/{cfg.get('experiment', 'exp')}"))
    metrics = cfg.get("metrics", ["ndcg@10", "mrr@10", "recall@100", "recall@1000", "map"])

    first_stage_ms = _warm_first_stage(ctx)
    log.info("first stage: %.1f ms/query", first_stage_ms)

    runs: dict[str, Run] = {}
    per_query: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    for spec in specs:
        name = spec["name"]
        system = build_system(spec, ctx)
        run: Run = {}
        diags = []
        ce_pairs = 0
        t0 = time.perf_counter()
        for qid in ctx.dataset.queries:
            ranking, diag = system(qid)
            run[qid] = ranking
            ce_pairs += diag.get("ce_pairs", 0)
            if diag:
                diags.append({"qid": qid, **diag})
        ms = 1000 * (time.perf_counter() - t0) / max(1, len(run))
        ctx.save_ce_cache()
        runs[name] = run
        per_query[name] = evaluate(run, ctx.dataset.qrels, metrics)
        summary[name] = {m: round(mean(v), 4) for m, v in per_query[name].items()}
        summary[name]["ms_per_query"] = round(ms, 1)
        summary[name]["ce_pairs_per_query"] = round(ce_pairs / max(1, len(run)), 1)
        if any("expanded" in d for d in diags):
            summary[name]["frac_expanded"] = round(
                sum(d.get("expanded", False) for d in diags) / len(run), 3)
        write_trec_run(run, out_dir / "runs" / f"{name}.trec", tag=name, depth=ctx.depth)
        if diags:
            diag_dir = out_dir / "diagnostics"
            diag_dir.mkdir(parents=True, exist_ok=True)
            with (diag_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
                for d in diags:
                    fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        log.info("%-22s %s", name, summary[name])

    comparisons = compare_systems(per_query, cfg.get("references", []),
                                  cfg.get("test_metrics", ["ndcg@10", "recall@100"]),
                                  cfg.get("n_resamples", 10000), cfg.get("holm_family"))
    result = {"config": cfg, "first_stage_ms_per_query": round(first_stage_ms, 1),
              "summary": summary, "comparisons": comparisons}
    write_json(result, out_dir / "results.json")
    write_json(per_query, out_dir / "per_query.json")
    (out_dir / "results.md").write_text(render_markdown(result, metrics), encoding="utf-8")
    return result


def compare_systems(per_query: dict, references: list[str], test_metrics: list[str],
                    n_resamples: int, holm_family: list[str] | None = None) -> dict:
    """RI, win/tie/loss and Holm-corrected randomization tests vs each reference.

    `holm_family` names the planned comparisons; the Holm correction runs over
    those systems only, and the others get no adjusted p-value. If it is not
    given, every system is in the family.
    """
    out: dict = {}
    for ref in references:
        if ref not in per_query:
            continue
        for m in test_metrics:
            raw, rows = {}, {}
            for name, pq in per_query.items():
                if name == ref:
                    continue
                a, b = pq[m], per_query[ref][m]
                raw[name] = paired_randomization_test(a, b, n_resamples)
                w, t, l = win_tie_loss(a, b)
                rows[name] = {"delta": round(mean(a) - mean(b), 4), "RI": round(robustness_index(a, b), 3),
                              "win": w, "tie": t, "loss": l, "p": round(raw[name], 4)}
            family = {n: p for n, p in raw.items() if holm_family is None or n in holm_family}
            for name in rows:
                rows[name]["p_holm"] = None
            for name, p_adj in holm_correction(family).items():
                rows[name]["p_holm"] = round(p_adj, 4)
            out[f"{m} vs {ref}"] = rows
    return out


def render_markdown(result: dict, metrics: list[str]) -> str:
    cols = metrics + ["ms_per_query", "ce_pairs_per_query"]
    lines = [f"First stage: {result['first_stage_ms_per_query']} ms/query\n",
             "| system | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, s in result["summary"].items():
        lines.append(f"| {name} | " + " | ".join(str(s.get(c, "")) for c in cols) + " |")
    for title, rows in result["comparisons"].items():
        lines += ["", f"### {title}", "", "| system | delta | RI | W/T/L | p | p (Holm) |",
                  "|---|---|---|---|---|---|"]
        for name, r in rows.items():
            lines.append(f"| {name} | {r['delta']:+.4f} | {r['RI']:+.3f} | "
                         f"{r['win']}/{r['tie']}/{r['loss']} | {r['p']} | "
                         f"{'-' if r['p_holm'] is None else r['p_holm']} |")
    return "\n".join(lines) + "\n"
