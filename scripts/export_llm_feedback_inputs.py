"""Requests for the CSQE and LLM-PRF baselines, for the GPU server (server/llm_fb).

    python scripts/export_llm_feedback_inputs.py      # -> server/dgqe_llm_baselines.zip

Feedback documents are computed here, with the frozen first stages of each test set:
BM25 top-10 (CSQE), BM25 top-3 (Q2D/PRF, CoT/PRF) and, NFCorpus only, the dense top-10 that
DGQE judges (CSQE with DGQE's evidence). Settings: progress/step8_llm_feedback/README.md.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from dgqe.experiment import build_context, load_config
from dgqe.generation.feedback_prompts import csqe_messages, keqe_messages, prf_messages, truncate
from dgqe.retrieval.base import ranked_ids

SETS = {"nfcorpus_tr": "configs/nfcorpus_tr_heldout.yaml", "nfcorpus_en": "configs/nfcorpus_heldout_notitle.yaml",
        "fiqa_tr": "configs/fiqa_tr_test.yaml", "fiqa_en": "configs/fiqa_en_test.yaml"}
DENSE_SETS = {"nfcorpus_tr", "nfcorpus_en"}       # FiQA embeddings are not available locally yet
CSQE = dict(n=2, temperature=1.0, max_tokens=1024)            # authors' code
PRF = dict(n=1, temperature=0.0, max_tokens=256)              # not stated in the paper: greedy
OUT = Path("server/dgqe_llm_baselines.zip")


def requests(name: str, path: str):
    need = {"dense"} if name in DENSE_SETS else set()
    ctx = build_context(load_config(path), need)
    ds, lang = ctx.dataset, ctx.dataset.language
    doc = lambda d: truncate(ds.doc_texts[ds.doc_index(d)])  # noqa: E731
    for q, text in ds.queries.items():
        bm25 = [doc(d) for d in ranked_ids(ctx.lexical_ranking(q), 10)]
        yield dict(qid=q, method="keqe", messages=keqe_messages(text, lang), **CSQE)
        yield dict(qid=q, method="csqe_bm25", messages=csqe_messages(text, bm25, lang), **CSQE)
        if name in DENSE_SETS:
            dense = [doc(d) for d in ranked_ids(ctx.dense_ranking(q), 10)]
            yield dict(qid=q, method="csqe_dense", messages=csqe_messages(text, dense, lang), **CSQE)
        for kind in ("q2d_prf", "cot_prf"):
            yield dict(qid=q, method=kind, messages=prf_messages(kind, text, bm25[:3], lang), **PRF)


def main() -> None:
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("README.txt", "run.sh", "run_llm.py"):
            z.write(f"server/llm_fb/{f}", f"dgqe_llm/{f}")
        for name, path in SETS.items():
            rows = list(requests(name, path))
            z.writestr(f"dgqe_llm/inputs/requests_{name}.jsonl",
                       "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print(f"{name}: {len(rows)} requests, {sum(r['n'] for r in rows)} generations")
    print(f"{OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
