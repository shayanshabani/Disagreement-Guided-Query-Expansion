"""Run files (TREC format) and JSON helpers."""

from __future__ import annotations

import json
from pathlib import Path

from dgqe.retrieval.base import Run, ranked_ids


def write_trec_run(run: Run, path: str | Path, tag: str, depth: int = 1000) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for qid in sorted(run):
            for rank, d in enumerate(ranked_ids(run[qid], depth), start=1):
                fh.write(f"{qid} Q0 {d} {rank} {run[qid][d]:.6f} {tag}\n")


def read_trec_run(path: str | Path) -> Run:
    run: Run = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            qid, _, d, _, score, _ = line.split()
            run.setdefault(qid, {})[d] = float(score)
    return run


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
