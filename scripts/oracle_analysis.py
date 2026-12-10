"""Pilot analysis: where do relevant documents come from (lexical / dense /
both / neither), how good is the disagreement pool, and does disagreement
track the dense-vs-lexical gap? Run this first on a new collection.

    python scripts/oracle_analysis.py configs/scifact_smoke.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dgqe.analysis import oracle_buckets
from dgqe.experiment import build_context, load_config
from dgqe.method.disagreement import PoolConfig
from dgqe.utils.io import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--max-queries", type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    if args.max_queries:
        cfg["dataset"]["max_queries"] = args.max_queries
    ctx = build_context(cfg, required={"dense"})
    dgqe_spec = next((s for s in cfg["systems"] if s["name"] == "dgqe"), {})
    pool_cfg = PoolConfig(**dgqe_spec.get("pool", {}))
    result = oracle_buckets(ctx, pool_cfg=pool_cfg)
    out = Path(cfg.get("output_dir", "runs/exp")) / "oracle_analysis.json"
    write_json(result, out)
    print(json.dumps(result, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
