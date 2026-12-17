"""Input package of colab/dgqe_rerank100.ipynb (progress/step6_rerank_baseline).

    python scripts/export_rerank_inputs.py      # -> colab/send_to_friend/dgqe_rerank100_inputs.zip

Per set and judge: the (query, document) pairs in the top-100 of the hybrid run or of the
DGQE run with that judge, and 200 pairs with their known score (a check on Colab).
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

from rerank_study import SETS, read_run

from dgqe.data.loaders import load_beir_dataset
from dgqe.experiment import ce_cache_file, load_config
from dgqe.retrieval.base import ranked_ids

OUT = Path("colab/send_to_friend/dgqe_rerank100_inputs.zip")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name: str, rows) -> None:
            z.writestr(f"inputs/{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

        for name, (cfg_path, base_dir, judges) in SETS.items():
            cfg = load_config(cfg_path)
            d = cfg["dataset"]
            ds = load_beir_dataset(d["path"], split=d["split"], language=d["language"], use_title=d["use_title"])
            hybrid = read_run(base_dir, "hybrid_rrf")
            add(f"queries_{name}", ({"qid": q, "text": t} for q, t in ds.queries.items()))
            add(f"docs_{name}", ({"doc_id": i, "text": t} for i, t in zip(ds.doc_ids, ds.doc_texts)))
            for judge, ((model, max_len), dgqe_dir, dgqe_sys) in judges.items():
                dgqe = read_run(dgqe_dir, dgqe_sys)
                pairs = [{"qid": q, "doc_id": doc} for q in sorted(hybrid)
                         for doc in sorted(set(ranked_ids(hybrid[q], 100)) | set(ranked_ids(dgqe[q], 100)))]
                add(f"pairs_{name}_{judge}", pairs)
                cfg["cross_encoder"] = {"model": model, "max_length": max_len}
                cache = json.loads(ce_cache_file(cfg, ds).read_text(encoding="utf-8"))
                known = [{**p, "score": cache[p["qid"]][p["doc_id"]]} for p in pairs
                         if p["doc_id"] in cache.get(p["qid"], {})]
                add(f"check_{name}_{judge}", random.Random(13).sample(known, 200))
                print(f"{name} {judge}: {len(pairs)} pairs ({len(known)} with a known score)")
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
