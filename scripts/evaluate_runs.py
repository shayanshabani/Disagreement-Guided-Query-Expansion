"""Re-evaluate saved TREC run files against qrels (no retrieval needed).

    python scripts/evaluate_runs.py data/scifact runs/scifact_smoke/runs/*.trec \
        --reference hybrid_rrf
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dgqe.data.loaders import load_qrels
from dgqe.evaluation.metrics import evaluate, mean
from dgqe.experiment import compare_systems
from dgqe.utils.io import read_trec_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--metrics", nargs="*", default=["ndcg@10", "mrr@10", "recall@100", "map"])
    ap.add_argument("--reference", nargs="*", default=[])
    args = ap.parse_args()

    qrels = load_qrels(Path(args.dataset_dir) / "qrels" / f"{args.split}.tsv")
    per_query = {}
    for path in args.runs:
        run = read_trec_run(path)
        q = {k: v for k, v in qrels.items() if k in run}   # evaluate the queries that were run
        name = Path(path).stem
        per_query[name] = evaluate(run, q, args.metrics)
        print(f"{name:24s} " + "  ".join(f"{m}={mean(v):.4f}" for m, v in per_query[name].items()))
    for title, rows in compare_systems(per_query, args.reference, args.metrics[:1], 10000).items():
        print(f"\n{title}")
        for name, r in rows.items():
            print(f"  {name:24s} {r}")


if __name__ == "__main__":
    main()
