"""Package for the GPU server (server/fiqa): texts, BM25 rankings and known values to check.

    python scripts/export_fiqa_inputs.py      # -> server/dgqe_fiqa_server.zip
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import numpy as np

from dgqe.data.loaders import load_beir_dataset
from dgqe.experiment import build_context, load_config
from dgqe.generation.base import PROMPTS
from dgqe.retrieval.base import ranked_ids

SETS = {"fiqa_tr": "configs/fiqa_tr_test.yaml", "fiqa_en": "configs/fiqa_en_test.yaml"}
OUT = Path("server/dgqe_fiqa_server.zip")


def main() -> None:
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name: str, rows) -> None:
            z.writestr(f"dgqe_fiqa/inputs/{name}.jsonl",
                       "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

        for f in ("README.txt", "run.sh", "run_gpu.py"):
            z.write(f"server/fiqa/{f}", f"dgqe_fiqa/{f}")
        for name, path in SETS.items():
            ctx = build_context(load_config(path), set())
            ds = ctx.dataset
            add(f"docs_{name}", ({"doc_id": i, "text": t} for i, t in zip(ds.doc_ids, ds.doc_texts)))
            add(f"queries_{name}", ({"qid": q, "text": t} for q, t in ds.queries.items()))
            prompt = PROMPTS[ds.language]["passage"]      # exactly what HyDE / query2doc ask for
            add(f"prompts_{name}", ({"prompt": prompt.format(q=t), "lang": ds.language, "qid": q}
                                    for q, t in ds.queries.items()))
            add(f"bm25_{name}", ({"qid": q, "docs": ranked_ids(ctx.lexical_ranking(q), 1000)} for q in ds.queries))
            print(f"{name}: {len(ds.doc_ids)} documents, {len(ds.queries)} queries")

        # known values from the NFCorpus-TR runs
        ds = load_beir_dataset("data/nfcorpus-tr", split="heldout", language="tr", use_title=False)
        emb = np.load("cache/emb_nfcorpus-tr_ae6107912525.npy")
        rng = random.Random(13)
        add("check_e5", ({"text": ds.doc_texts[i], "emb": [round(float(x), 6) for x in emb[i]]}
                         for i in rng.sample(range(len(emb)), 20)))
        for judge, cache in (("mmini", "cache/ce_nfcorpus-tr_eafa6e365911.json"),
                             ("bge", "cache/ce_nfcorpus-tr_8aaca2ba6b78.json")):
            c = json.loads(Path(cache).read_text())
            known = [(q, d) for q in sorted(ds.queries) for d in sorted(c.get(q, {}))]
            add(f"check_{judge}", ({"query": ds.queries[q], "text": ds.doc_texts[ds.doc_index(d)], "score": c[q][d]}
                                   for q, d in rng.sample(known, 100)))
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
