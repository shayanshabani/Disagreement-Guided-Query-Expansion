"""Split the unused training queries of a collection into a tuning and a
held-out set, without near-duplicates.

    python scripts/split_queries.py data/nfcorpus --tune 500

Two queries count as near-duplicates if their normalised text is equal or the
Jaccard overlap of their relevant documents is at least --jaccard. Queries that
are near-duplicates of a dev or test query are dropped, and only one query of
each group of near-duplicates is kept. This avoids leakage between the splits,
and it keeps the per-query differences independent, as the paired
randomization test needs. Writes qrels/tune.tsv and qrels/heldout.tsv.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from dgqe.data.loaders import load_qrels


def norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def duplicate_groups(texts: dict[str, str], rels: dict[str, set[str]], jaccard: float) -> dict[str, str]:
    """Map every query id to the representative (smallest id) of its group."""
    parent = {q: q for q in texts}

    def find(q: str) -> str:
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    by_text, by_doc = defaultdict(list), defaultdict(list)
    for q in sorted(texts):
        by_text[texts[q]].append(q)
        for d in rels[q]:
            by_doc[d].append(q)
    pairs = {(a, b) for qs in by_text.values() for a, b in zip(qs, qs[1:])}
    for q in texts:
        shared: dict[str, int] = defaultdict(int)
        for d in rels[q]:
            for other in by_doc[d]:
                if other > q:
                    shared[other] += 1
        pairs |= {(q, o) for o, n in shared.items()
                  if n >= jaccard * (len(rels[q]) + len(rels[o]) - n)}
    for a, b in pairs:
        ra, rb = sorted((find(a), find(b)))
        parent[rb] = ra
    return {q: find(q) for q in texts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir")
    ap.add_argument("--tune", type=int, default=500, help="number of tuning queries")
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    root = Path(args.dataset_dir)
    with (root / "queries.jsonl").open(encoding="utf-8") as fh:
        text = {str(r["_id"]): norm(r["text"]) for r in map(json.loads, fh)}
    qrels = {s: load_qrels(root / "qrels" / f"{s}.tsv") for s in ("train", "dev", "test")}
    rels = {q: set(docs) for split in qrels.values() for q, docs in split.items()}
    group = duplicate_groups({q: text[q] for q in rels}, rels, args.jaccard)

    used = {group[q] for s in ("dev", "test") for q in qrels[s]}
    free = [q for q in qrels["train"] if group[q] not in used]
    one_per_group = sorted({group[q]: q for q in sorted(free, reverse=True)}.values())
    random.Random(args.seed).shuffle(one_per_group)
    splits = {"tune": one_per_group[: args.tune], "heldout": one_per_group[args.tune:]}
    for name, qids in splits.items():
        with (root / "qrels" / f"{name}.tsv").open("w", encoding="utf-8") as fh:
            fh.write("query-id\tcorpus-id\tscore\n")
            for q in sorted(qids):
                for d, r in qrels["train"][q].items():
                    fh.write(f"{q}\t{d}\t{r}\n")
    print(f"train {len(qrels['train'])} -> {len(free)} after removing near-duplicates of dev/test "
          f"-> {len(one_per_group)} after keeping one query per group")
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
