"""Download a BEIR-layout dataset hosted on Hugging Face (corpus.jsonl,
queries.jsonl, qrels/<split>.jsonl) and store it in our BEIR format.

    python scripts/prepare_hf_beir.py selmanbaysan/scifact-tr --name scifact-tr

SciFact-TR (selmanbaysan/scifact-tr) is a Turkish translation of SciFact with
the same 5,183 documents and qrels, which gives a parallel English/Turkish
comparison with data/scifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    files = [f.path for f in HfApi().list_repo_tree(args.repo, repo_type="dataset", recursive=True)
             if f.__class__.__name__ == "RepoFile"]
    target = Path(args.out) / args.name
    (target / "qrels").mkdir(parents=True, exist_ok=True)
    for fname in ("corpus.jsonl", "queries.jsonl"):
        src = hf_hub_download(args.repo, fname, repo_type="dataset")
        (target / fname).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")
    for path in files:
        if not (path.startswith("qrels/") and path.endswith(".jsonl")):
            continue
        split = Path(path).stem
        src = hf_hub_download(args.repo, path, repo_type="dataset")
        with open(src, encoding="utf-8") as fin, (target / "qrels" / f"{split}.tsv").open("w", encoding="utf-8") as fout:
            fout.write("query-id\tcorpus-id\tscore\n")
            n = 0
            for line in fin:
                if line.strip():
                    r = json.loads(line)
                    fout.write(f"{r['query-id']}\t{r['corpus-id']}\t{int(float(r['score']))}\n")
                    n += 1
        print(f"qrels/{split}.tsv: {n} judgments")
    print(f"done -> {target}")


if __name__ == "__main__":
    main()
