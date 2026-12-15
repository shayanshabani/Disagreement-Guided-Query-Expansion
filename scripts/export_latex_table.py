"""Turn <run_dir>/results.json into a LaTeX table body for the report.

    python scripts/export_latex_table.py runs/scifact_smoke report/smoke_results.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLS = [("ndcg@10", "nDCG@10"), ("mrr@10", "MRR@10"), ("recall@100", "R@100"),
        ("map", "MAP"), ("ce_pairs_per_query", "CE/q"), ("ms_per_query", "ms/q")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--reference", default="hybrid_rrf")
    args = ap.parse_args()

    res = json.loads((Path(args.run_dir) / "results.json").read_text())
    comp = res["comparisons"].get(f"ndcg@10 vs {args.reference}", {})
    lines = []
    for name, s in res["summary"].items():
        cells = [name.replace("_", r"\_")]
        for key, _ in COLS:
            v = s.get(key)
            if v is None:
                cells.append("--")
            else:
                cells.append(f"{v:.3f}" if key not in ("ce_pairs_per_query", "ms_per_query") else f"{v:g}")
        r = comp.get(name)
        cells.append(f"{r['RI']:+.2f}" if r else "--")
        p = r.get("p_holm") if r else None     # None: system outside the Holm family
        cells.append("--" if p is None else "$<$.001" if p < 0.001 else f"{p:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(lines)} rows)")


if __name__ == "__main__":
    main()
