"""Figures for the final report (report/final_report.tex; most are also used by report/main.tex), from the NFCorpus and FiQA runs of steps 1-8.

    python report/figures/make_final_figures.py

Reads runs/<experiment>/{per_query.json,runs/*.trec,diagnostics/*.jsonl} and the qrels,
and writes PDF figures next to this script. Numbers that exist only in a progress
README (tune study of step 3) are written out below with their source.
The older figures main_*.pdf come from the SciFact runs (make_figures.py).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"

# Validated categorical order (blue, orange, aqua, yellow) + neutral grays.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID, GRAY = "#191919", "#666666", "#d9d9d9", "#8c8c8c"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": "#888888",
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.titlesize": 8, "legend.fontsize": 6.5, "lines.linewidth": 1.5,
})


def per_query(run: str, system: str, metric: str = "ndcg@10") -> dict[str, float]:
    return json.loads((RUNS / run / "per_query.json").read_text())[system][metric]


def bootstrap_ci(values: np.ndarray, n: int = 10000, seed: int = 13) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- main results
MAIN = {  # label -> (run for TR, run for EN without titles, system, family)
    "BM25": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "bm25", "classic"),
    "Dense (mE5)": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "dense", "classic"),
    "HyDE (Qwen 7B)": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "hyde", "llm"),
    "query2doc (Qwen 7B)": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "query2doc", "llm"),
    "RM3": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "rm3", "classic"),
    "CoT/PRF (Qwen 7B)": ("nfcorpus_tr_heldout_llmfb", "nfcorpus_heldout_notitle_llmfb", "cot_prf", "llm"),
    "CSQE (Qwen 7B)": ("nfcorpus_tr_heldout_llmfb", "nfcorpus_heldout_notitle_llmfb", "csqe", "llm"),
    "Hybrid RRF": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "hybrid_rrf", "classic"),
    "Dense PRF (no judge)": ("nfcorpus_tr_heldout", "nfcorpus_heldout_notitle", "dense_prf", "classic"),
    "DGQE, mMiniLM judge": ("nfcorpus_tr_heldout", "nfcorpus_heldout_notitle", "dgqe_soft", "ours"),
    "DGQE, bge judge": ("nfcorpus_tr_gpu_heldout", "nfcorpus_notitle_gpu_heldout", "dgqe_bge", "ours"),
}
FAMILY = {"classic": (GRAY, "classic / no LLM"), "llm": (ORANGE, "LLM expansion"),
          "ours": (BLUE, "DGQE (ours)")}


def main_results() -> dict:
    out = {}
    for label, (tr, en, sysname, fam) in MAIN.items():
        for lang, run in (("tr", tr), ("en", en)):
            v = np.array(list(per_query(run, sysname).values()))
            out[(label, lang)] = (v.mean(), *bootstrap_ci(v), fam)
    return out


SHORT = {"Dense (mE5)": "Dense", "HyDE (Qwen 7B)": "HyDE (7B)", "query2doc (Qwen 7B)": "query2doc (7B)",
         "CoT/PRF (Qwen 7B)": "CoT/PRF (7B)", "CSQE (Qwen 7B)": "CSQE (7B)",
         "Dense PRF (no judge)": "Dense PRF", "DGQE, mMiniLM judge": "DGQE, mMiniLM", "DGQE, bge judge": "DGQE, bge"}


def fig_main(res: dict) -> None:
    labels = list(MAIN)
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.6), sharey=True)
    for ax, lang, title in zip(axes, ("tr", "en"), ("Turkish", "English (no titles)")):
        for i, lab in enumerate(labels):
            m, lo, hi, fam = res[(lab, lang)]
            c = FAMILY[fam][0]
            ax.plot([lo, hi], [i, i], color=c, lw=1.5, solid_capstyle="round")
            ax.plot(m, i, "o", ms=4.5, color=c, mec="white", mew=0.8, zorder=3)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05 if lang == "tr" else 0.03))
    fig.supxlabel("nDCG@10 with 95% bootstrap CI (1,524 held-out queries)", fontsize=7, x=0.6, y=0.13)
    axes[0].set_yticks(range(len(labels)), [SHORT.get(l, l) for l in labels])
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=4.5) for c, _ in FAMILY.values()]
    fig.legend(handles, [n for _, n in FAMILY.values()], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, -0.03), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    fig.savefig(OUT / "final_main.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------- graphical abstract bar
def fig_ga(res: dict) -> None:
    rows = ["BM25", "query2doc (Qwen 7B)", "HyDE (Qwen 7B)", "RM3", "CSQE (Qwen 7B)", "DGQE, mMiniLM judge"]
    names = ["BM25", "query2doc (LLM)", "HyDE (LLM)", "RM3", "CSQE (LLM)", "DGQE (ours)"]
    fig, ax = plt.subplots(figsize=(2.15, 1.6))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        m, lo, hi, fam = res[(r, "tr")]
        c = FAMILY[fam][0]
        ax.plot([lo, hi], [i, i], color=c, lw=1.5, solid_capstyle="round")
        ax.plot(m, i, "o", ms=5, color=c, mec="white", mew=0.8, zorder=3)
        ax.text(hi + 0.003, i, f"{m:.3f}", va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(y, names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0.23, 0.335)
    ax.set_xticks([0.25, 0.30])
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("nDCG@10 (95% CI), 1,524 Turkish queries", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(OUT / "ga_results.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------- DGQE against every baseline, 4 test sets
# title -> (main run, run with query2doc/hyde, run with the LLM feedback systems, rerank run)
TESTS = {
    "NFCorpus, Turkish": ("nfcorpus_tr_heldout", "nfcorpus_tr_gpu_heldout", "nfcorpus_tr_heldout_llmfb", "rerank_tr_mmini"),
    "NFCorpus, English": ("nfcorpus_heldout_notitle", "nfcorpus_notitle_gpu_heldout", "nfcorpus_heldout_notitle_llmfb", "rerank_en_notitle_mmini"),
    "FiQA, Turkish": ("fiqa_tr_test", "fiqa_tr_test_llm", "fiqa_tr_test_llmfb", "rerank_fiqa_tr_mmini"),
    "FiQA, English": ("fiqa_en_test", "fiqa_en_test_llm", "fiqa_en_test_llmfb", "rerank_fiqa_en_mmini"),
}
BASELINES = [("RM3", 0, "rm3"), ("Dense PRF", 0, "dense_prf"), ("query2doc", 1, "query2doc"), ("HyDE", 1, "hyde"),
             ("Q2D/PRF", 2, "q2d_prf"), ("CoT/PRF", 2, "cot_prf"), ("CSQE", 2, "csqe"), ("Hybrid RRF", 0, "hybrid_rrf"),
             ("Hybrid, rerank 10", 3, "hybrid_rr10"), ("Hybrid, rerank 100", 3, "hybrid_rr100")]


def fig_transfer() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.35), sharey=True)
    series = [("dgqe_soft", "DGQE", BLUE, "o", -0.17), ("dgqe_soft_hybrid", "DGQE + dense", AQUA, "D", 0.17)]
    for ax, (title, runs) in zip(axes, TESTS.items()):
        for sysname, label, c, marker, off in series:
            ours = per_query(runs[0], sysname)
            for i, (_, r, base) in enumerate(BASELINES):
                ref = per_query(runs[r], base)
                diff = np.array([ours[q] - ref[q] for q in ours])
                lo, hi = bootstrap_ci(diff)
                ax.plot([lo, hi], [i + off] * 2, color=c, lw=1.3, solid_capstyle="round")
                ax.plot(diff.mean(), i + off, marker, ms=3.8, color=c, mec="white", mew=0.6, zorder=3,
                        label=label if i == 0 else None)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axes[0].set_yticks(range(len(BASELINES)), [b[0] for b in BASELINES])
    axes[0].invert_yaxis()
    fig.supxlabel("nDCG@10 difference, ours $-$ baseline (95% paired bootstrap CI; right of zero: ours is better)",
                  fontsize=7, x=0.57, y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.57, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
    fig.savefig(OUT / "final_transfer.pdf", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------- parameter study
def summary(run: str) -> dict:
    return json.loads((RUNS / run / "results.json").read_text())["summary"]


def fig_params() -> None:
    dev = summary("nfcorpus_dev_expansion")
    d = lambda s: dev[s]["ndcg@10"] - dev["rm3"]["ndcg@10"]          # noqa: E731
    trt, ent = summary("nfcorpus_tr_gpu_tune"), summary("nfcorpus_notitle_gpu_tune")
    Ts = [0.5, 1, 2, 3, 5]
    tname = lambda t: f"dgqe_bge_T{t:g}" if t != 0.5 else "dgqe_bge_T0.5"  # noqa: E731
    panels = [
        ("judge temperature $T$", [
            ("EN dev, mMiniLM", BLUE, [1, 3, 10], [d("soft_T1"), d("dgqe_soft"), d("soft_T10")]),
            ("EN tune, bge", AQUA, Ts, [ent[tname(t)]["ndcg@10"] - ent["rm3"]["ndcg@10"] for t in Ts]),
            ("TR tune, bge", ORANGE, Ts, [trt[tname(t)]["ndcg@10"] - trt["rm3"]["ndcg@10"] for t in Ts]),
        ], True),
        ("feedback passages $k$", [("EN dev", BLUE, [5, 10, 15], [d("soft_k5"), d("dgqe_soft"), d("soft_k15")])], False),
        ("expansion terms $n_T$", [("EN dev", BLUE, [10, 20, 30], [d("soft_n10"), d("dgqe_soft"), d("soft_n30")])], False),
        (r"expansion weight $\alpha$", [("EN dev", BLUE, [0.3, 0.4, 0.5, 0.6],
                                         [d("soft_a03"), d("soft_a04"), d("dgqe_soft"), d("soft_a06")])], False),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.7), sharey=True)
    for ax, (title, series, logx) in zip(axes, panels):
        for name, c, xs, ys in series:
            ax.plot(xs, ys, "-o", color=c, ms=4, mec="white", mew=0.8, label=name)
        ax.axhline(0, color=GRAY, lw=0.8, ls="--")
        if logx:
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 3, 5, 10], ["0.5", "1", "2", "3", "5", "10"])
            ax.minorticks_off()
        ax.set_xlabel(title)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    # dense PRF without a judge, EN dev, for scale
    for ax in axes[1:]:
        ax.axhline(d("dense_prf"), color=YELLOW, lw=1.2, ls=":")
    axes[0].set_ylabel("nDCG@10 gain over RM3")
    axes[0].legend(frameon=False, loc="lower right", handlelength=1.2)
    axes[1].text(15, d("dense_prf") - 0.0015, "dense PRF, no judge (EN dev)", fontsize=5.5,
                 color=TEXT2, ha="right", va="top")
    axes[1].text(15, 0.0012, "RM3", fontsize=5.5, color=TEXT2, ha="right", va="bottom")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "final_params.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------ morphology x expansion
# Step 3 tune study, 500 Turkish tune queries, nDCG@10 (progress/step3_turkish_nfcorpus/README.md,
# produced by progress/step3_turkish_nfcorpus/tune_study.py).
MORPH = {
    "surface": (0.231, 0.249, 0.278, 0.299),
    "Snowball": (0.251, 0.268, 0.284, 0.311),
    "Zeyrek stem": (0.258, 0.273, 0.297, 0.313),
    "Zeyrek root": (0.264, 0.276, 0.295, 0.315),
    "F5": (0.267, 0.275, 0.297, 0.313),
    "F5 + Z. root": (0.273, 0.284, 0.296, 0.316),
}


def fig_morph() -> None:
    names = list(MORPH)
    sys_ = [("BM25", GRAY), ("RM3", YELLOW), ("dense PRF", AQUA), ("DGQE", BLUE)]
    fig, ax = plt.subplots(figsize=(3.4, 1.85))
    x = np.arange(len(names))
    for j, (s, c) in enumerate(sys_):
        ys = [MORPH[n][j] for n in names]
        ax.plot(x, ys, "-o", color=c, ms=4, mec="white", mew=0.8)
        ax.text(x[-1] + 0.15, ys[-1], s, va="center", fontsize=6.5, color=TEXT)
    ax.set_xticks(x, ["surface", "Snow-\nball", "Zeyrek\nstem", "Zeyrek\nroot", "F5", "F5 +\nZ. root"],
                  fontsize=6.5)
    ax.set_xlim(-0.3, len(names) - 0.3)
    ax.set_ylabel("nDCG@10 (tune, 500 q.)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "final_morph.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------ disagreement thirds
def fig_delta() -> None:
    runs = [("EN, titles", "nfcorpus_heldout_two_source", BLUE),
            ("EN, no titles", "nfcorpus_heldout_notitle", AQUA),
            ("Turkish", "nfcorpus_tr_heldout", ORANGE)]
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    for name, run, c in runs:
        with (RUNS / run / "diagnostics" / "dgqe_soft.jsonl").open() as fh:
            delta = {r["qid"]: r["disagreement"] for r in map(json.loads, fh)}
        dg, rm = per_query(run, "dgqe_soft"), per_query(run, "rm3")
        qids = sorted(delta, key=lambda q: (delta[q], q))
        groups = np.array_split(np.array(qids, dtype=object), 3)
        gains = [np.mean([dg[q] - rm[q] for q in g]) for g in groups]
        cis = [bootstrap_ci(np.array([dg[q] - rm[q] for q in g])) for g in groups]
        off = {"EN, titles": -0.12, "EN, no titles": 0.0, "Turkish": 0.12}[name]
        xs = np.arange(3) + off
        for xi, (lo, hi) in zip(xs, cis):
            ax.plot([xi, xi], [lo, hi], color=c, lw=1.2)
        ax.plot(xs, gains, "o-", color=c, ms=4, mec="white", mew=0.8, label=name)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--")
    ax.set_xticks(range(3), ["low $\\delta$\n(retrievers agree)", "middle", "high $\\delta$\n(disagree)"])
    ax.set_ylabel("DGQE $-$ RM3, nDCG@10")
    ax.legend(frameon=False, loc="upper left", ncol=3, handlelength=1.2, columnspacing=0.8)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "final_delta.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------ problem: who finds what
def read_trec(path: Path, depth: int) -> dict[str, set[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for line in path.read_text().splitlines():
        q, _, d, rank, *_ = line.split()
        if int(rank) <= depth:
            out[q].append(d)
    return {q: set(v) for q, v in out.items()}


def read_qrels(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for line in path.read_text().splitlines()[1:]:
        q, d, s = line.split("\t")
        if int(s) > 0:
            out[q].add(d)
    return out


def fig_problem() -> dict:
    sets = [("English", "nfcorpus_heldout_notitle", "nfcorpus"),
            ("Turkish", "nfcorpus_tr_heldout", "nfcorpus-tr")]
    buckets = [("both", "both", BLUE), ("lex", "BM25 only", YELLOW), ("den", "dense only", ORANGE)]
    stats = {}
    for name, run, data in sets:
        qrels = read_qrels(ROOT / "data" / data / "qrels" / "heldout.tsv")
        for depth in (10, 100):
            L = read_trec(RUNS / run / "runs" / "bm25.trec", depth)
            D = read_trec(RUNS / run / "runs" / "dense.trec", depth)
            c = defaultdict(int)
            for q, rel in qrels.items():
                for d in rel:
                    inl, ind = d in L.get(q, ()), d in D.get(q, ())
                    c["both" if inl and ind else "lex" if inl else "den" if ind else "none"] += 1
            found = c["both"] + c["lex"] + c["den"]      # relevant docs at least one retriever finds
            stats[(name, depth)] = {k: c[k] / found for k, _, _ in buckets}
            stats[(name, depth)]["found_of_all"] = found / sum(c.values())
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.15), sharey=True)
    names = [s[0] for s in sets]
    for ax, depth in zip(axes, (10, 100)):
        left = np.zeros(len(names))
        for k, lab, c in buckets:
            vals = np.array([100 * stats[(n, depth)][k] for n in names])
            ax.barh(names, vals, left=left, color=c, edgecolor="white", linewidth=1.0, height=0.62, label=lab)
            for i, v in enumerate(vals):
                if v >= 7:
                    ax.text(left[i] + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if c in (BLUE, ORANGE) else TEXT)
            left += vals
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.set_title(f"top-{depth}")
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.08),
               handlelength=1, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    fig.savefig(OUT / "final_problem.pdf", bbox_inches="tight")
    plt.close(fig)
    return stats


if __name__ == "__main__":
    res = main_results()
    for (lab, lang), (m, lo, hi, _) in sorted(res.items(), key=lambda x: (x[0][1], x[1][0])):
        print(f"{lang} {lab:24s} {m:.3f} [{lo:.3f}, {hi:.3f}]")
    fig_main(res)
    fig_ga(res)
    fig_transfer()
    fig_params()
    fig_morph()
    fig_delta()
    for k, v in fig_problem().items():
        print(k, {a: round(100 * b, 1) for a, b in v.items()})
    print("figures written to", OUT)
