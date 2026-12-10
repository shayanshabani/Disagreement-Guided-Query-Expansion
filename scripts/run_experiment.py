"""Run all (or selected) systems from a config and write results.

    python scripts/run_experiment.py configs/scifact_smoke.yaml
    python scripts/run_experiment.py configs/scifact_smoke.yaml --only bm25_surface dgqe
    python scripts/run_experiment.py configs/scifact_smoke.yaml --max-queries 10
"""

from __future__ import annotations

import argparse
import logging

from dgqe.experiment import load_config, run_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--only", nargs="*", help="run only these system names")
    ap.add_argument("--max-queries", type=int, help="override dataset.max_queries")
    ap.add_argument("--with-llm", action="store_true", help="also run generator-based systems")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    if args.max_queries:
        cfg["dataset"]["max_queries"] = args.max_queries
    if not args.with_llm:
        cfg["systems"] = [s for s in cfg["systems"] if s["type"] not in {"hyde", "query2doc"}]
    result = run_experiment(cfg, only=args.only)
    out = cfg.get("output_dir", f"runs/{cfg.get('experiment', 'exp')}")
    print(f"\nresults written to {out}/results.md")
    for name, s in result["summary"].items():
        print(f"  {name:24s} " + "  ".join(f"{k}={v}" for k, v in s.items()))


if __name__ == "__main__":
    main()
