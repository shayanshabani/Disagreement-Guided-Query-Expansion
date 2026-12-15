"""Bring the results of colab/dgqe_gpu.ipynb back into the local caches.

    python scripts/import_colab_outputs.py colab/outputs

- rerank_scores.jsonl -> the cross-encoder cache of each set (cache/ce_<dataset>_<hash>.json),
  for every judge in the file, so a config with ``cross_encoder: {model: ...,
  max_length: ..., precomputed: true}`` reads them without loading the model.
- The 1,000 mMiniLM sanity scores per set are compared with the laptop's scores
  of the same pairs; a mismatch means the texts on Colab were not the local texts.
- pseudo_docs.jsonl is used as it is (``generator: {file: colab/outputs/pseudo_docs.jsonl}``);
  here it is only checked for completeness.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dgqe.data.loaders import load_beir_dataset
from dgqe.experiment import ce_cache_file, load_config

SETS = {"tr": "configs/nfcorpus_tr_heldout.yaml",
        "en_notitle": "configs/nfcorpus_heldout_notitle.yaml"}
MAX_LENGTH = {"BAAI/bge-reranker-v2-m3": 512, "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1": 384}
SANITY = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", nargs="?", default="colab/outputs")
    args = ap.parse_args()
    out = Path(args.outputs)

    scores: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in read_jsonl(out / "rerank_scores.jsonl"):
        scores[(r["set"], r["model"])][r["qid"]][r["doc_id"]] = r["score"]

    for (name, model), new in sorted(scores.items()):
        cfg = load_config(SETS[name])
        cfg["cross_encoder"] = {"model": model, "max_length": MAX_LENGTH[model]}
        d = cfg["dataset"]
        ds = load_beir_dataset(d["path"], split=d.get("split", "test"), language=d.get("language", "en"),
                               use_title=d.get("use_title", True))
        path = ce_cache_file(cfg, ds)
        n = sum(len(v) for v in new.values())
        if model == SANITY:                  # compare, never overwrite the laptop's scores
            local = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            a, b = [], []
            for q, docs in new.items():
                for doc, s in docs.items():
                    if doc in local.get(q, {}):
                        a.append(s)
                        b.append(local[q][doc])
            if not a:
                print(f"{name} sanity: none of the {n} pairs is in {path} (run the local tune first)")
                continue
            a, b = np.array(a), np.array(b)
            corr = np.corrcoef(a, b)[0, 1]
            print(f"{name} sanity ({len(a)} pairs): max |colab - local| = {np.abs(a - b).max():.3f}, "
                  f"corr = {corr:.4f}  -> {'OK' if corr > 0.99 else 'MISMATCH: check the texts'}")
            continue
        cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for q, docs in new.items():
            cache.setdefault(q, {}).update(docs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache), encoding="utf-8")
        print(f"{name} {model}: {n} scores -> {path}")

    gen = out / "pseudo_docs.jsonl"
    if gen.exists():
        rows = read_jsonl(gen)
        want = {r["prompt"] for r in read_jsonl(Path("colab/inputs/prompts.jsonl"))}
        have = {r["prompt"] for r in rows}
        sizes = sorted({len(r["outputs"]) for r in rows})
        empty = sum(not t.strip() for r in rows for t in r["outputs"])
        print(f"pseudo_docs: {len(have & want)}/{len(want)} prompts, outputs per prompt {sizes}, "
              f"empty outputs {empty}, model {rows[0].get('model')}")


if __name__ == "__main__":
    main()
