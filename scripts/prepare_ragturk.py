"""Download RAGTurk (metunlp/ragturk on Hugging Face) and convert it to BEIR format.

    python scripts/prepare_ragturk.py                 # -> data/ragturk/

Source: the structured Wikipedia part (formal_5k/dataset/json/*.json, one file
per article with its chunks and generated questions). Each question lists the
chunk ids it was generated from (`related_chunk_ids`); those are the qrels.

Output (BEIR layout, see src/dgqe/data/loaders.py):
    corpus.jsonl    one record per chunk; _id = "<article_id>__<chunk_id>",
                    title = article title, text = chunk content
    queries.jsonl   one record per question (+ "category": FACTUAL / INTERPRETATION,
                    "article": article id)
    qrels/dev.tsv, qrels/test.tsv
                    article-grouped split: all questions of an article fall in
                    the same split, so tuning on dev never sees test articles.
    stats.json

The web-news part (raw/articles/*.md) is markdown-only and is not converted.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

REPO = "metunlp/ragturk"
PATTERN = "formal_5k/dataset/json/*.json"


def download(raw_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, repo_type="dataset", allow_patterns=[PATTERN], local_dir=raw_dir)
    return raw_dir / "formal_5k" / "dataset" / "json"


def convert(json_dir: Path, out: Path, dev_fraction: float, seed: int) -> dict:
    files = sorted(json_dir.glob("*.json"))
    articles = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        art = d["article"]
        chunks = {c["id"]: c["content"].strip() for c in d.get("chunks", []) if c.get("content", "").strip()}
        questions = d.get("questions", {}).get("items", [])
        articles.append((art["id"], art.get("title", ""), chunks, questions))

    rng = random.Random(seed)
    ids = sorted(a[0] for a in articles)
    rng.shuffle(ids)
    dev_ids = set(ids[: round(len(ids) * dev_fraction)])

    out.mkdir(parents=True, exist_ok=True)
    (out / "qrels").mkdir(exist_ok=True)
    stats = Counter()
    seen_docs = set()
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as fc, \
         (out / "queries.jsonl").open("w", encoding="utf-8") as fq, \
         (out / "qrels" / "dev.tsv").open("w", encoding="utf-8") as fdev, \
         (out / "qrels" / "test.tsv").open("w", encoding="utf-8") as ftest:
        for fh in (fdev, ftest):
            fh.write("query-id\tcorpus-id\tscore\n")
        for aid, title, chunks, questions in articles:
            stats["articles"] += 1
            for cid, text in chunks.items():
                did = f"{aid}__{cid}"
                if did in seen_docs:
                    continue
                seen_docs.add(did)
                fc.write(json.dumps({"_id": did, "title": title, "text": text}, ensure_ascii=False) + "\n")
                stats["chunks"] += 1
            split = "dev" if aid in dev_ids else "test"
            for i, q in enumerate(questions):
                rel = [c for c in q.get("related_chunk_ids", []) if c in chunks]
                if not q.get("question", "").strip() or not rel:
                    stats["questions_skipped"] += 1
                    continue
                qid = f"{aid}__q{i}"
                fq.write(json.dumps({"_id": qid, "text": q["question"].strip(),
                                     "category": q.get("category", ""), "article": aid},
                                    ensure_ascii=False) + "\n")
                target = fdev if split == "dev" else ftest
                for c in rel:
                    target.write(f"{qid}\t{aid}__{c}\t1\n")
                stats[f"questions_{split}"] += 1
                stats[f"category_{q.get('category', 'NA')}"] += 1
                stats["qrels"] += len(rel)
    stats = dict(stats)
    stats["avg_relevant_per_question"] = round(stats["qrels"] / max(1, stats["questions_dev"] + stats["questions_test"]), 2)
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/ragturk_raw")
    ap.add_argument("--out", default="data/ragturk")
    ap.add_argument("--dev-fraction", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    json_dir = download(Path(args.raw))
    stats = convert(json_dir, Path(args.out), args.dev_fraction, args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
