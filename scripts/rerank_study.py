"""Reranking baselines with the judge DGQE uses, from saved runs and saved scores.

    python scripts/rerank_study.py                                   # 10 pairs, cached scores
    python scripts/rerank_study.py --scores colab/outputs/rerank100  # adds depth 100 (Colab)
    python scripts/rerank_study.py --sets fiqa_tr fiqa_en --scores colab/outputs/fiqa

No index and no model is loaded: rankings come from the held-out TREC runs, judge scores
from cache/ce_*.json or from the files of colab/dgqe_rerank100.ipynb
(scores_<set>_<judge>.jsonl). A missing score is an error. Writes
runs/rerank_<set>_<judge>/{per_query.json,results.md}. Plan: progress/step6_rerank_baseline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dgqe.data.loaders import load_beir_dataset
from dgqe.evaluation.metrics import evaluate, mean
from dgqe.evaluation.robustness import win_tie_loss
from dgqe.evaluation.significance import holm_correction, paired_randomization_test
from dgqe.experiment import ce_cache_file, load_config
from dgqe.retrieval.base import Run, ranked_ids, truncate
from dgqe.retrieval.fusion import rrf
from dgqe.retrieval.rerank import apply_rerank
from dgqe.utils.io import write_json

METRICS = ["ndcg@10", "recall@100", "recall@1000", "map"]
TESTED = ["ndcg@10", "recall@100", "map"]
MINI = ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", 384)
BGE = ("BAAI/bge-reranker-v2-m3", 512)
# set -> config, run with bm25/dense/hybrid, and per judge (model, DGQE run, DGQE system)
SETS = {
    "tr": ("configs/nfcorpus_tr_heldout.yaml", "runs/nfcorpus_tr_heldout",
           {"mmini": (MINI, "runs/nfcorpus_tr_heldout", "dgqe_soft"),
            "bge": (BGE, "runs/nfcorpus_tr_gpu_heldout", "dgqe_bge")}),
    "en_notitle": ("configs/nfcorpus_heldout_notitle.yaml", "runs/nfcorpus_heldout_notitle",
                   {"mmini": (MINI, "runs/nfcorpus_heldout_notitle", "dgqe_soft"),
                    "bge": (BGE, "runs/nfcorpus_notitle_gpu_heldout", "dgqe_bge")}),
    "fiqa_tr": ("configs/fiqa_tr_test.yaml", "runs/fiqa_tr_test",
                {"mmini": (MINI, "runs/fiqa_tr_test", "dgqe_soft"),
                 "bge": (BGE, "runs/fiqa_tr_test_bge", "dgqe_soft")}),
    "fiqa_en": ("configs/fiqa_en_test.yaml", "runs/fiqa_en_test",
                {"mmini": (MINI, "runs/fiqa_en_test", "dgqe_soft"),
                 "bge": (BGE, "runs/fiqa_en_test_bge", "dgqe_soft")}),
}


def read_run(run_dir: str, system: str) -> Run:
    """Saved ranking with score = -rank: the stored scores are rounded and would create ties."""
    run: Run = {}
    with (Path(run_dir) / "runs" / f"{system}.trec").open(encoding="utf-8") as fh:
        for line in fh:
            qid, _, doc, rank, *_ = line.split()
            run.setdefault(qid, {})[doc] = -float(rank)
    return run


def rerank(run: Run, depth: int, scores: dict, max_missing: int = 0) -> Run:
    """max_missing: so many unscored documents in total are allowed; they go below the scored ones."""
    out, n_missing = {}, 0
    for q, ranking in run.items():
        head = ranked_ids(ranking, depth)
        missing = [d for d in head if d not in scores.get(q, {})]
        n_missing += len(missing)
        if n_missing > max_missing:
            raise KeyError(f"query {q}: {len(missing)} of the top {depth} have no judge score")
        out[q] = apply_rerank(ranking, head, np.array([scores[q].get(d, -99.0) for d in head]))
    if n_missing:
        print(f"{n_missing} of the top-{depth} pairs have no judge score; placed below the scored ones")
    return out


def fuse(a: Run, b: Run) -> Run:
    """RRF cut to 1000 documents, the depth of the saved runs."""
    return {q: truncate(rrf([a[q], b[q]], k=60, depth=1000), 1000) for q in a}


def tests(per_query: dict, pairs: list[tuple[str, str, str]]) -> list[str]:
    lines = []
    for m in TESTED:
        p = {k: paired_randomization_test(per_query[a][m], per_query[b][m], 10000) for k, a, b in pairs}
        holm = holm_correction(p)
        for k, a, b in pairs:
            x, y = per_query[a][m], per_query[b][m]
            lines.append(f"| {k} | {m} | {a} - {b} | {mean(x) - mean(y):+.4f} | "
                         f"{'%d/%d/%d' % win_tie_loss(x, y)} | {p[k]:.4f} | {holm[k]:.4f} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", help="folder with the Colab score files; adds the depth-100 systems")
    ap.add_argument("--sets", nargs="+", default=["tr", "en_notitle"], choices=list(SETS))
    args = ap.parse_args()

    for name in args.sets:
        cfg_path, base_dir, judges = SETS[name]
        cfg = load_config(cfg_path)
        d = cfg["dataset"]
        ds = load_beir_dataset(d["path"], split=d["split"], language=d["language"], use_title=d["use_title"])
        bm25, dense, hybrid = (read_run(base_dir, s) for s in ("bm25", "dense", "hybrid_rrf"))
        for judge, ((model, max_len), dgqe_dir, dgqe_sys) in judges.items():
            cfg["cross_encoder"] = {"model": model, "max_length": max_len}
            cache = json.loads(ce_cache_file(cfg, ds).read_text(encoding="utf-8"))
            dgqe = read_run(dgqe_dir, dgqe_sys)
            dense10 = rerank(dense, 10, cache)
            runs = {"bm25": (bm25, 0), "dense": (dense, 0), "hybrid_rrf": (hybrid, 0), "dgqe": (dgqe, 10),
                    "dense_rr10": (dense10, 10), "bm25+dense_rr10": (fuse(bm25, dense10), 10)}
            families = [[("K1", "dgqe", "dense_rr10"), ("K2", "dgqe", "bm25+dense_rr10")]]
            if args.scores:
                new: dict = {}
                with (Path(args.scores) / f"scores_{name}_{judge}.jsonl").open(encoding="utf-8") as fh:
                    for r in map(json.loads, fh):
                        new.setdefault(r["qid"], {})[r["doc_id"]] = r["score"]
                both = [(s, cache[q][doc]) for q, docs in new.items() for doc, s in docs.items()
                        if doc in cache.get(q, {})]
                a, b = np.array(both).T
                corr = np.corrcoef(a, b)[0, 1]
                print(f"{name} {judge}: {len(both)} pairs also in the cache, corr {corr:.4f}, "
                      f"max diff {np.abs(a - b).max():.3f}")
                if corr < 0.99:
                    raise SystemExit("the Colab scores do not match the cached ones: check the texts")
                runs |= {"hybrid_rr10": (rerank(hybrid, 10, new), 10),
                         "hybrid_rr100": (rerank(hybrid, 100, new, max_missing=25 if name == "fiqa_en" else 0), 100)}
                family = [("K3", "dgqe", "hybrid_rr10"), ("K5", "dgqe", "hybrid_rr100")]
                if not name.startswith("fiqa"):        # the DGQE top-100 was not scored on FiQA
                    runs["dgqe_rr100"] = (rerank(dgqe, 100, new), 110)
                    family.insert(1, ("K4", "dgqe_rr100", "hybrid_rr100"))
                families.append(family)
            per_query = {s: evaluate(r, ds.qrels, METRICS) for s, (r, _) in runs.items()}

            # the rankings read back from disk must give the published numbers
            for s, run_dir, key in (("dgqe", dgqe_dir, dgqe_sys), ("hybrid_rrf", base_dir, "hybrid_rrf")):
                old = json.loads((Path(run_dir) / "per_query.json").read_text())[key]["ndcg@10"]
                assert all(abs(old[q] - v) < 1e-9 for q, v in per_query[s]["ndcg@10"].items()), s

            lines = [f"# {name}, judge {model}, {len(ds.qrels)} held-out queries", "",
                     "| system | " + " | ".join(METRICS) + " | pairs |", "|---" * (len(METRICS) + 2) + "|"]
            lines += [f"| {s} | " + " | ".join(f"{mean(per_query[s][m]):.4f}" for m in METRICS) + f" | {n} |"
                      for s, (_, n) in runs.items()]
            lines += ["", "| | metric | comparison | difference | W/T/L | p | p (Holm) |", "|---|---|---|---|---|---|---|"]
            for fam in families:
                lines += tests(per_query, fam)
            out = Path(f"runs/rerank_{name}_{judge}")
            write_json(per_query, out / "per_query.json")
            (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            print("\n".join(lines), "\n")


if __name__ == "__main__":
    main()
