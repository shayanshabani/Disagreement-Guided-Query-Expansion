"""Figures for the project report (report/main.tex).

    python report/figures/make_figures.py

Reads runs/<experiment>/ outputs and writes PDF figures next to this script.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# Categorical order (blue, orange, aqua, yellow); diverging pair blue <-> red.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GAIN, LOSS, TEXT, GRID = "#257de0", "#ec4647", "#191919", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": "#888888",
    "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def oracle_figure(datasets: list[tuple[str, str]], out: str = "oracle.pdf") -> None:
    """Share of relevant documents found by both / one / no retriever (top-10 and top-100)."""
    buckets = [("both", "Both"), ("lexical_only", "Lexical only"),
               ("dense_only", "Dense only"), ("neither", "Neither")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 0.35 + 0.4 * len(datasets)), sharey=True)
    labels = [name for name, _ in datasets]
    data = [json.loads((ROOT / "runs" / run / "oracle_analysis.json").read_text())
            for _, run in datasets]
    for ax, cut in zip(axes, ["@10", "@100"]):
        left = [0.0] * len(datasets)
        for (key, _), color in zip(buckets, SERIES):
            vals = [100 * d[cut][key]["share"] for d in data]
            ax.barh(labels, vals, left=left, color=color, edgecolor="white", linewidth=1.0, height=0.6)
            for i, v in enumerate(vals):
                if v >= 12:
                    ax.text(left[i] + v / 2, i, f"{v:.0f}", ha="center", va="center",
                            fontsize=6.5, color="white" if color != SERIES[3] else TEXT)
            left = [a + b for a, b in zip(left, vals)]
        ax.set_xlim(0, 100)
        ax.set_title(f"top-{cut[1:]}", fontsize=8)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.tick_params(axis="y", length=0)
        ax.invert_yaxis() if ax is axes[0] else None
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES]
    fig.legend(handles, [b for _, b in buckets], loc="lower center", ncol=4, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.6, -0.02), handlelength=1, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    fig.savefig(OUT / out, bbox_inches="tight")
    plt.close(fig)


def per_query_figure(run: str, systems: list[tuple[str, str]], reference: str,
                     metric: str = "ndcg@10", out: str = "per_query.pdf") -> None:
    """Sorted per-query differences of each system against `reference`, one row per system."""
    pq = json.loads((ROOT / "runs" / run / "per_query.json").read_text())
    b = pq[reference][metric]
    fig, axes = plt.subplots(len(systems), 1, figsize=(3.4, 0.85 * len(systems) + 0.3), sharex=True, sharey=True)
    for ax, (system, label) in zip(axes, systems):
        a = pq[system][metric]
        diffs = sorted((a[q] - b[q] for q in b), reverse=True)
        ax.bar(range(len(diffs)), diffs, width=1.0,
               color=[GAIN if d > 0 else LOSS for d in diffs], linewidth=0)
        ax.axhline(0, color="#888888", linewidth=0.6)
        ax.set_xlim(-1, len(diffs))
        ax.set_xticks([])
        ax.set_ylim(-1.05, 1.05)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        win = sum(d > 0 for d in diffs); loss = sum(d < 0 for d in diffs)
        ax.text(0.5, 0.95, f"{label}: {win} better / {len(diffs) - win - loss} same / {loss} worse",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=TEXT)
    axes[-1].set_xlabel(f"queries, sorted by difference (n = {len(b)})")
    fig.supylabel(r"$\Delta$ nDCG@10 vs. hybrid RRF", fontsize=7.5)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(OUT / out, bbox_inches="tight")
    plt.close(fig)


def summary(run: str) -> dict:
    """Per-system summary with exact means (results.json rounds to 4 decimals)."""
    out = json.loads((ROOT / "runs" / run / "results.json").read_text())["summary"]
    per_query = json.loads((ROOT / "runs" / run / "per_query.json").read_text())
    for system, metrics in per_query.items():
        out[system].update({m: sum(v.values()) / len(v) for m, v in metrics.items()})
    return out


def morphology_figure(run: str = "scifact_tr_tuned", out: str = "main_morphology.pdf") -> None:
    """nDCG@10 and Recall@100 of BM25 on each lexical field (one panel per metric)."""
    s = summary(run)
    fields = [("bm25_surface", "surface form"), ("bm25_zeyrek_stem", "Zeyrek stem"),
              ("bm25_snowball", "Snowball"), ("bm25_zeyrek_root", "Zeyrek root"),
              ("bm25_prefix5", "F5 (first 5 letters)")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.45), sharey=True)
    for ax, (metric, title, lo, hi) in zip(axes, [("ndcg@10", "nDCG@10", 0.50, 0.65),
                                                  ("recall@100", "Recall@100", 0.78, 0.93)]):
        vals = [s[k][metric] for k, _ in fields]
        colors = ["#b0b0b0"] + [SERIES[0]] * (len(fields) - 1)
        ax.barh(range(len(fields)), vals, color=colors, height=0.62, linewidth=0)
        for i, v in enumerate(vals):
            ax.text(v + (hi - lo) * 0.015, i, f"{v:.3f}", va="center", fontsize=6.5, color=TEXT)
        ax.set_xlim(lo, hi)
        ax.set_title(title, fontsize=8)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(fields)), [n for _, n in fields])
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / out, bbox_inches="tight")
    plt.close(fig)


def judge_threshold_figure(out: str = "main_threshold.pdf") -> None:
    """Development split: nDCG@10 and share of expanded queries against the judge threshold."""
    a = summary("scifact_tr_dev_dgqe")
    b = summary("scifact_tr_dev_dgqe2")
    alpha05 = [(0.1, a["tau01"]), (0.2, a["tau02"]), (0.3, a["tau03"]), (0.5, a["dgqe"]),
               (0.7, b["tau07"]), (0.9, b["tau09"])]
    alpha03 = [(0.5, b["a03"]), (0.7, b["tau07_a03"]), (0.9, b["tau09_a03"])]
    hybrid = a["hybrid_rrf"]["ndcg@10"]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.5))
    ax = axes[0]
    for pts, color, label in [(alpha05, SERIES[0], r"$\alpha=0.5$"), (alpha03, SERIES[1], r"$\alpha=0.3$")]:
        ax.plot([t for t, _ in pts], [r["ndcg@10"] for _, r in pts], color=color, linewidth=1.5,
                marker="o", markersize=3.5, label=label)
    ax.axhline(hybrid, color="#888888", linewidth=0.8, linestyle="--")
    ax.text(0.1, hybrid + 0.0012, "hybrid RRF", fontsize=6, color=TEXT)
    ax.set_title("nDCG@10", fontsize=8)
    ax.legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.2)
    ax = axes[1]
    ax.plot([t for t, _ in alpha05], [100 * r["frac_expanded"] for _, r in alpha05], color=SERIES[0],
            linewidth=1.5, marker="o", markersize=3.5)
    ax.set_title("expanded queries (%)", fontsize=8)
    ax.set_ylim(0, 45)
    for ax in axes:
        ax.set_xlabel(r"judge threshold $\tau_+$", fontsize=7)
        ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
        ax.tick_params(labelsize=6.5)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / out, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    oracle_figure([("SciFact", "scifact_full"),
                   ("SciFact-TR\nsurface+stem", "scifact_tr_full"),
                   ("SciFact-TR\nF5+root", "scifact_tr_tuned"),
                   ("RAGTurk\n(30 q)", "ragturk_smoke")], out="main_oracle.pdf")
    per_query_figure("scifact_tr_tuned", [("dense_prf_bm25", "no judge"),
                                          ("dgqe_pool_dense_topk", "judged"),
                                          ("dgqe", "DGQE")],
                     "hybrid_rrf", out="main_per_query.pdf")
    morphology_figure()
    judge_threshold_figure()
    print("figures written to", OUT)
