"""Bring dgqe_fiqa_outputs.zip (server/fiqa) into the local caches.

    python scripts/import_fiqa_outputs.py colab/outputs/fiqa     # the unpacked folder

Document embeddings -> cache/emb_<set>_<hash>.npy, judge scores -> cache/ce_<set>_<hash>.json.
Afterwards the configs/fiqa_*_test*.yaml runs load no document encoder work and no judge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dgqe.data.loaders import load_beir_dataset
from dgqe.experiment import ce_cache_file, load_config
from dgqe.retrieval.dense import embedding_cache_file

SETS = {"fiqa_tr": "configs/fiqa_tr_test", "fiqa_en": "configs/fiqa_en_test"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outputs", nargs="?", default="colab/outputs/fiqa")
    out = Path(ap.parse_args().outputs)
    for name, cfg_path in SETS.items():
        for judge, suffix in (("mmini", ""), ("bge", "_bge")):
            cfg = load_config(f"{cfg_path}{suffix}.yaml")
            d = cfg["dataset"]
            ds = load_beir_dataset(d["path"], split=d["split"], language=d["language"], use_title=d["use_title"])
            if judge == "mmini":
                emb = np.load(out / f"emb_{name}.npz")["docs"].astype(np.float32)
                assert emb.shape[0] == ds.num_docs and np.isfinite(emb).all()
                path = embedding_cache_file(cfg["cache_dir"], cfg["dense"]["model"], cfg["dense"]["doc_prefix"],
                                            ds.name, ds.doc_ids, ds.doc_texts)
                np.save(path, emb)
                print(f"{name}: {emb.shape} embeddings -> {path}")
            cache: dict = {}
            with (out / f"scores_{name}_{judge}.jsonl").open(encoding="utf-8") as fh:
                for r in map(json.loads, fh):
                    cache.setdefault(r["qid"], {})[r["doc_id"]] = r["score"]
            assert set(cache) == set(ds.queries), "queries are missing"
            path = ce_cache_file(cfg, ds)
            path.write_text(json.dumps(cache), encoding="utf-8")
            print(f"{name} {judge}: {sum(map(len, cache.values()))} scores -> {path}")


if __name__ == "__main__":
    main()
