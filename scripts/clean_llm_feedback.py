"""Sensitivity check for step 8: CSQE with clean KEQE passages.

At temperature 1.0 Qwen2.5-7B mixes Chinese into most Turkish KEQE passages. This replaces
the two KEQE passages of each query by the first two passages generated for HyDE / query2doc
(same model, T=0.7 with the model's default top-p / top-k); extractions stay as they are.

    python scripts/clean_llm_feedback.py     # -> colab/outputs/llm_fb/outputs_<set>_clean.jsonl
"""

import json
from pathlib import Path

from dgqe.generation.base import PROMPTS

FB = Path("colab/outputs/llm_fb")
NF = "colab/outputs/pseudo_docs.jsonl"
SOURCES = {"nfcorpus_tr": (NF, "data/nfcorpus-tr", "tr"), "nfcorpus_en": (NF, "data/nfcorpus", "en"),
           "fiqa_tr": ("colab/outputs/fiqa/pseudo_docs_fiqa_tr.jsonl", "data/fiqa-tr", "tr"),
           "fiqa_en": ("colab/outputs/fiqa/pseudo_docs_fiqa_en.jsonl", "data/fiqa", "en")}


def read(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


for name, (src, data, lang) in SOURCES.items():
    clean = {r["prompt"]: r["outputs"][:2] for r in read(src)}      # queries with the same text share one entry
    queries = {r["_id"]: r["text"] for r in read(f"{data}/queries.jsonl")}
    rows = read(FB / f"outputs_{name}.jsonl")
    for r in rows:
        if r["method"] == "keqe":
            r["outputs"] = clean[PROMPTS[lang]["passage"].format(q=queries[r["qid"]])]
    (FB / f"outputs_{name}_clean.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(name, sum(r["method"] == "keqe" for r in rows), "queries")
