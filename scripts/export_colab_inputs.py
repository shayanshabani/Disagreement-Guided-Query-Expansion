"""Export what the GPU notebook (colab/dgqe_gpu.ipynb) needs, nothing more.

    python scripts/export_colab_inputs.py            # -> colab/inputs/*.jsonl, colab/dgqe_inputs.zip

For every set (a config + its tune and held-out queries):
  prompts.jsonl      one prompt per query, the exact text HyDE / query2doc use
                     (dgqe.generation.base.PROMPTS[language]["passage"])
  pairs_<set>.jsonl  (query id, doc id) of the judge pool, i.e. the dense top-k
  queries_<set>.jsonl, docs_<set>.jsonl   the texts of those pairs, exactly as
                     the local runs see them (titles dropped where the config says)
The dense rankings come from the local embedding cache, so the pool on Colab is
the pool of the local runs.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from dgqe.experiment import build_context, load_config
from dgqe.generation.base import PROMPTS
from dgqe.retrieval.base import ranked_ids

SETS = {"tr": "configs/nfcorpus_tr_heldout.yaml",
        "en_notitle": "configs/nfcorpus_heldout_notitle.yaml"}


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="colab/inputs")
    ap.add_argument("--splits", nargs="+", default=["tune", "heldout"])
    ap.add_argument("--pool", type=int, default=10, help="dense top-k scored by the judge")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    prompts: dict[str, dict] = {}
    for name, cfg_path in SETS.items():
        queries, pairs, docs = {}, [], {}
        for split in args.splits:
            cfg = load_config(cfg_path)
            cfg["dataset"]["split"] = split
            cfg["lexical_fields"] = [{"kind": "surface"}]      # only the dense side is needed
            ctx = build_context(cfg, {"dense"})
            lang = ctx.dataset.language
            for qid, text in ctx.dataset.queries.items():
                queries[qid] = text
                p = PROMPTS.get(lang, PROMPTS["en"])["passage"].format(q=text)
                prompts.setdefault(p, {"prompt": p, "lang": lang, "qid": qid})
                for d in ranked_ids(ctx.dense_ranking(qid), args.pool):
                    pairs.append({"qid": qid, "doc_id": d})
                    docs[d] = ctx.doc_text(d)
        pairs = list({(r["qid"], r["doc_id"]): r for r in pairs}.values())
        print(f"{name}: {len(queries)} queries, {len(pairs)} pairs, {len(docs)} docs")
        write_jsonl(out / f"queries_{name}.jsonl", ({"qid": q, "text": t} for q, t in queries.items()))
        write_jsonl(out / f"pairs_{name}.jsonl", pairs)
        write_jsonl(out / f"docs_{name}.jsonl", ({"doc_id": d, "text": t} for d, t in docs.items()))
    n = write_jsonl(out / "prompts.jsonl", prompts.values())
    print(f"prompts: {n}")

    zpath = out.parent / "dgqe_inputs.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob("*.jsonl")):
            z.write(f, f"inputs/{f.name}")
    print(f"upload this file to Colab: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
