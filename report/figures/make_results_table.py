"""Table 3 of report/final_report.tex: all systems on the four test sets.

    PYTHONPATH=src python report/figures/make_results_table.py     # -> report/figures/results_table.tex

Marks compare each row with DGQE that uses the same judge (two-sided paired randomization
tests, Holm over all rows of a column): $-$ the row is significantly worse, $+$ better.
A comparison that was not significant in its smaller planned family is not marked either.
"""

import json
from pathlib import Path

from dgqe.evaluation.metrics import mean
from dgqe.evaluation.significance import holm_correction, paired_randomization_test

ROOT = Path(__file__).resolve().parents[2]
# main run, bge run, query2doc/HyDE run, LLM feedback run, rerank runs
SETS = [("nfcorpus_tr_heldout", "nfcorpus_tr_gpu_heldout", "nfcorpus_tr_gpu_heldout", "nfcorpus_tr_heldout_llmfb", "rerank_tr"),
        ("nfcorpus_heldout_notitle", "nfcorpus_notitle_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "nfcorpus_heldout_notitle_llmfb", "rerank_en_notitle"),
        ("fiqa_tr_test", "fiqa_tr_test_bge", "fiqa_tr_test_llm", "fiqa_tr_test_llmfb", "rerank_fiqa_tr"),
        ("fiqa_en_test", "fiqa_en_test_bge", "fiqa_en_test_llm", "fiqa_en_test_llmfb", "rerank_fiqa_en")]
ROWS = [  # label, run index ("mini"/"bge" = rerank run), system, judge whose DGQE it is compared with
    ("BM25 (no expansion)", 0, "bm25", "m"), ("Dense (mE5)", 0, "dense", "m"), ("Hybrid RRF", 0, "hybrid_rrf", "m"),
    ("RM3", 0, "rm3", "m"), ("Dense PRF (no judge)", 0, "dense_prf", "m"), None,
    ("query2doc", 2, "query2doc", "m"), ("HyDE", 2, "hyde", "m"), ("Q2D/PRF", 3, "q2d_prf", "m"),
    ("CoT/PRF", 3, "cot_prf", "m"), ("CSQE", 3, "csqe", "m"), ("CSQE, DGQE's passages", 3, "csqe_dense", "m"), None,
    ("Rerank 10, mMiniLM", "mmini", "hybrid_rr10", "m"), ("Rerank 10, bge", "bge", "hybrid_rr10", "b"),
    ("Rerank 100, mMiniLM", "mmini", "hybrid_rr100", "m"), ("Rerank 100, bge", "bge", "hybrid_rr100", "b"), None,
    (r"\textbf{DGQE}, mMiniLM", 0, "dgqe_soft", None), (r"\textbf{DGQE}, bge", 1, "dgqe", None),
    (r"\textbf{DGQE + dense}, mMiniLM", 0, "dgqe_soft_hybrid", "m"), (r"\textbf{DGQE + dense}, bge", 1, "dgqe_soft_hybrid", "b"),
]
# step 6, K3: p_H = .065 in the planned family (Turkish NFCorpus, nDCG@10, bge judge)
NOT_SIGNIFICANT_AS_PLANNED = {("Rerank 10, bge", 0)}
METRICS = ("ndcg@10", "recall@100")


def column(runs, metric):
    load = lambda r: json.loads((ROOT / "runs" / r / "per_query.json").read_text())  # noqa: E731
    data = {i: load(r) for i, r in enumerate(runs[:4])} | {j: load(f"{runs[4]}_{j}") for j in ("mmini", "bge")}
    bge = "dgqe_bge" if "dgqe_bge" in data[1] else "dgqe_soft"
    ours = {"m": data[0]["dgqe_soft"][metric], "b": data[1][bge][metric]}
    vals, p = {}, {}
    for row in filter(None, ROWS):
        label, r, s, judge = row
        s = bge if s == "dgqe" else s
        if s not in data[r]:
            continue
        v = data[r][s][metric]
        vals[label] = mean(v)
        if judge:
            p[label] = paired_randomization_test(v, ours[judge], 10000)
            vals[label, "d"] = mean(v) - mean(ours[judge])
    return vals, holm_correction(p)


def main():
    cols = [column(runs, m) for runs in SETS for m in METRICS]
    lines = []
    for row in ROWS:
        if row is None:
            lines.append(r"\midrule")
            continue
        cells = []
        for c, (vals, ph) in enumerate(cols):
            if row[0] not in vals:
                cells.append("--")
                continue
            best = max(v for k, v in vals.items() if isinstance(k, str))
            x = f"{vals[row[0]]:.3f}"
            x = rf"\textbf{{{x}}}" if round(vals[row[0]], 3) == round(best, 3) else x
            sig = ph.get(row[0], 1) < 0.05 and (row[0], c) not in NOT_SIGNIFICANT_AS_PLANNED
            x += r"\rlap{$^{-}$}" if sig and vals[row[0], "d"] < 0 else r"\rlap{$^{+}$}" if sig else ""
            cells.append(x)
        lines.append(" & ".join([row[0]] + cells) + r" \\")
        print(row[0], [(c, round(ph.get(row[0], -1), 4)) for c, (_, ph) in zip(cells, cols)])
    (Path(__file__).parent / "results_table.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
