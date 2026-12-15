"""Planned comparisons between systems of different runs on the same queries.

    python scripts/compare_runs.py \\
        --pair dgqe_mini=runs/nfcorpus_tr_heldout:dgqe_soft query2doc=runs/nfcorpus_tr_gpu_heldout:query2doc \\
        --pair dgqe_bge=runs/nfcorpus_tr_gpu_heldout:dgqe_bge dgqe_mini=runs/nfcorpus_tr_heldout:dgqe_soft

Each --pair is "A B" with NAME=RUN_DIR:SYSTEM; the table reports mean(A) - mean(B),
two-sided paired randomization p, and Holm-corrected p over all pairs given
(per metric). Runs must share the queries (checked).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dgqe.evaluation.robustness import win_tie_loss
from dgqe.evaluation.significance import holm_correction, paired_randomization_test


def load(spec: str, cache: dict) -> tuple[str, dict]:
    name, where = spec.split("=", 1)
    run, system = where.rsplit(":", 1)
    if run not in cache:
        cache[run] = json.loads((Path(run) / "per_query.json").read_text(encoding="utf-8"))
    if system not in cache[run]:
        raise KeyError(f"{system!r} not in {run}; have {sorted(cache[run])}")
    return name, cache[run][system]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A", "B"))
    ap.add_argument("--metrics", nargs="+", default=["ndcg@10", "recall@100", "map"])
    ap.add_argument("--n-resamples", type=int, default=10000)
    args = ap.parse_args()

    cache: dict = {}
    pairs = [(load(a, cache), load(b, cache)) for a, b in args.pair]
    for m in args.metrics:
        rows, pvals = [], {}
        for (na, a), (nb, b) in pairs:
            if set(a[m]) != set(b[m]):
                raise ValueError(f"{na} and {nb} do not have the same queries")
            key = f"{na} vs {nb}"
            p = paired_randomization_test(a[m], b[m], args.n_resamples)
            pvals[key] = p
            ma, mb = np.mean(list(a[m].values())), np.mean(list(b[m].values()))
            rows.append((key, ma, mb, p, "%d/%d/%d" % win_tie_loss(a[m], b[m])))
        holm = holm_correction(pvals)
        print(f"\n### {m}\n\n| comparison | A | B | A - B | W/T/L | p | p (Holm) |\n|---|---|---|---|---|---|---|")
        for key, ma, mb, p, wtl in rows:
            print(f"| {key} | {ma:.4f} | {mb:.4f} | {ma - mb:+.4f} | {wtl} | {p:.4f} | {holm[key]:.4f} |")


if __name__ == "__main__":
    main()
