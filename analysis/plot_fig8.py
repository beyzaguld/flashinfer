"""Plots + summary tables for Experiment 1 (Fig. 8 reproduction).

usage: python analysis/plot_fig8.py --results results --out results/figures
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DISTS = ["constant", "uniform", "skewed"]
HEADS = ["MHA", "GQA-4", "GQA-8"]

# Paper Fig. 8 (H100 SXM 80GB), values read from the figure labels, in %.
PAPER_DECODE = {  # heads -> {FlashInfer: [c,u,s], FlashAttention: [c,u,s]}
    "MHA": {"FlashInfer": [73, 65, 73], "FlashAttention": [70, 58, 53]},
    "GQA-4": {"FlashInfer": [43, 43, 52], "FlashAttention": [43, 36, 35]},
    "GQA-8": {"FlashInfer": [32, 29, 39], "FlashAttention": [32, 28, 29]},
}
PAPER_PREFILL = {"FlashInfer": [40, 39, 48], "FlashAttention": [37, 34, 44]}

COL = {"FlashInfer": "#1f77b4", "FlashAttention": "#ff7f0e",
       "FlashInfer-paper": "#9ecae1", "FlashAttention-paper": "#fdd0a2"}


def best_of(df, kernels, metric):
    sub = df[df.kernel.isin(kernels)]
    # pick, per (dist, seed), the best kernel; then average over seeds
    return sub.groupby(["dist", "seed"])[metric].max().groupby("dist").agg(["mean", "std"])


def agg(df, metric):
    return df.groupby(["kernel", "dist"])[metric].agg(["mean", "std"]).reset_index()


def decode_tables(df):
    out = {}
    for h in HEADS:
        d = df[(df["mode"] == "decode") & (df.heads == h)]
        if d.empty:
            continue
        a = agg(d, "bw_util")
        out[h] = a
    return out


def plot_decode(df, outdir, util_col="bw_util", tag=""):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, h in zip(axes, HEADS):
        d = df[(df["mode"] == "decode") & (df.heads == h)]
        if d.empty:
            continue
        fi = best_of(d, [k for k in d.kernel.unique() if k.startswith("FlashInfer")], util_col)
        fa = best_of(d, [k for k in d.kernel.unique() if k.startswith("FA")], util_col)
        x = np.arange(3)
        w = 0.2
        vals = [
            ("FlashInfer (ours)", [fi.loc[s, "mean"] * 100 for s in DISTS], [fi.loc[s, "std"] * 100 for s in DISTS], COL["FlashInfer"]),
            ("FlashAttention (ours)", [fa.loc[s, "mean"] * 100 for s in DISTS], [fa.loc[s, "std"] * 100 for s in DISTS], COL["FlashAttention"]),
            ("FlashInfer (paper)", PAPER_DECODE[h]["FlashInfer"], None, COL["FlashInfer-paper"]),
            ("FlashAttention (paper)", PAPER_DECODE[h]["FlashAttention"], None, COL["FlashAttention-paper"]),
        ]
        for i, (lab, v, e, c) in enumerate(vals):
            bars = ax.bar(x + (i - 1.5) * w, v, w, yerr=e, label=lab, color=c, capsize=2,
                          edgecolor="k" if "ours" in lab else None, linewidth=0.5)
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{val:.0f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in DISTS])
        ax.set_title(f"Decode {h}")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Bandwidth utilization (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Fig. 8 (top) reproduction: decode, batch 16, mean len 1024 "
                 "(ours: best FlashInfer config vs best of FA2/FA3; mean ± std over seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(outdir, f"fig8_decode{tag}.png"), dpi=160)
    plt.close(fig)


def plot_prefill(df, outdir, util_col="flops_util", tag=""):
    d = df[df["mode"] == "prefill"]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    fi = best_of(d, [k for k in d.kernel.unique() if k.startswith("FlashInfer")], util_col)
    fa = best_of(d, [k for k in d.kernel.unique() if k.startswith("FA")], util_col)
    x = np.arange(3)
    w = 0.2
    vals = [
        ("FlashInfer (ours)", [fi.loc[s, "mean"] * 100 for s in DISTS], [fi.loc[s, "std"] * 100 for s in DISTS], COL["FlashInfer"]),
        ("FlashAttention (ours)", [fa.loc[s, "mean"] * 100 for s in DISTS], [fa.loc[s, "std"] * 100 for s in DISTS], COL["FlashAttention"]),
        ("FlashInfer (paper)", PAPER_PREFILL["FlashInfer"], None, COL["FlashInfer-paper"]),
        ("FlashAttention (paper)", PAPER_PREFILL["FlashAttention"], None, COL["FlashAttention-paper"]),
    ]
    for i, (lab, v, e, c) in enumerate(vals):
        bars = ax.bar(x + (i - 1.5) * w, v, w, yerr=e, label=lab, color=c, capsize=2,
                      edgecolor="k" if "ours" in lab else None, linewidth=0.5)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{val:.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in DISTS])
    ax.set_ylabel("FLOPs utilization (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Fig. 8 (bottom) reproduction: causal prefill MHA, batch 16", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"fig8_prefill{tag}.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main_csv = os.path.join(a.results, "fig8_main.csv")
    df = pd.read_csv(main_csv)
    plot_decode(df, a.out)
    plot_prefill(df, a.out)


if __name__ == "__main__":
    main()
