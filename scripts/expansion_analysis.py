"""When does expansion help? Splits the queries of a finished run by query-level
disagreement (1 - RBO) and reports the gain of each expansion method over a
reference in every group.

    python scripts/expansion_analysis.py runs/nfcorpus_dev_expansion --systems rm3 dense_prf dgqe_soft

The groups have equal size and are formed from the disagreement values only, so
they do not depend on the effectiveness of any system. The disagreement values
are read from the diagnostics of --signal (any DGQE system of the run).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from dgqe.evaluation.significance import paired_randomization_test


def group_difference_test(high: np.ndarray, low: np.ndarray, n_resamples: int = 10000,
                          seed: int = 13) -> float:
    """Two-sided permutation test for equal mean gain in two groups of queries."""
    both, k = np.concatenate([high, low]), len(high)
    observed = abs(high.mean() - low.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_resamples):
        x = rng.permutation(both)
        hits += abs(x[:k].mean() - x[k:].mean()) >= observed - 1e-12
    return (hits + 1) / (n_resamples + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--systems", nargs="+", default=["rm3", "dense_prf", "dgqe_soft"])
    ap.add_argument("--reference", default="bm25")
    ap.add_argument("--signal", default="dgqe_soft")
    ap.add_argument("--metrics", nargs="+", default=["ndcg@10", "recall@100"])
    ap.add_argument("--groups", type=int, default=3)
    args = ap.parse_args()

    run = Path(args.run_dir)
    per_query = json.loads((run / "per_query.json").read_text(encoding="utf-8"))
    with (run / "diagnostics" / f"{args.signal}.jsonl").open(encoding="utf-8") as fh:
        delta = {d["qid"]: d["disagreement"] for d in map(json.loads, fh)}
    qids = sorted(delta, key=lambda q: (delta[q], q))
    groups = [list(g) for g in np.array_split(np.array(qids, dtype=object), args.groups)]

    for m in args.metrics:
        ref = per_query[args.reference][m]
        print(f"\n### {m}, gain over {args.reference}\n")
        head = [f"delta {delta[g[0]]:.2f}-{delta[g[-1]]:.2f} (n={len(g)})" for g in groups]
        print("| system | " + " | ".join(head) + " | highest - lowest | Spearman(delta, gain) |")
        print("|---" * (len(head) + 3) + "|")
        print(f"| {args.reference} (value) | "
              + " | ".join(f"{np.mean([ref[q] for q in g]):.3f}" for g in groups) + " | | |")
        for name in args.systems:
            pq = per_query[name][m]
            cells = []
            for g in groups:
                gain = np.mean([pq[q] - ref[q] for q in g])
                p = paired_randomization_test({q: pq[q] for q in g}, {q: ref[q] for q in g})
                cells.append(f"{gain:+.3f} (p={p:.3f})")
            high, low = (np.array([pq[q] - ref[q] for q in g]) for g in (groups[-1], groups[0]))
            cells.append(f"{high.mean() - low.mean():+.3f} (p={group_difference_test(high, low):.3f})")
            rho, p = spearmanr([delta[q] for q in qids], [pq[q] - ref[q] for q in qids])
            print(f"| {name} | " + " | ".join(cells) + f" | {rho:+.2f} (p={p:.3f}) |")


if __name__ == "__main__":
    main()
