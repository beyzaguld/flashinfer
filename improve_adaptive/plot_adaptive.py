"""Figures for the adaptive-dispatch improvement.

usage: python plot_adaptive.py --res results/adaptive
reads raw/*.csv, dispatch_eval.csv, dispatch_picks.csv, sim_*.csv; writes results/adaptive/fig_*.png
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

# fixed categorical order (dataviz reference palette); colour follows the kernel, never its rank
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
KCOL = {"FI-CC": PAL[0], "FI-TC": PAL[1], "FA2": PAL[2], "FA2-paged256": PAL[3], "FA3": PAL[4],
        "FI-R-FA2": PAL[0], "FI-R-FA3": PAL[1]}
TXT2 = "#666666"


def kcol(k):
    base = k.replace("-G", "").replace("-p256", "")
    return KCOL.get(base, KCOL.get(k, "#999999"))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(TXT2)
    ax.spines["bottom"].set_color(TXT2)
    ax.tick_params(colors="#191919", labelsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def heatmaps(picks, regime, out, dists=("constant", "skewed")):
    P = picks[(picks.regime == regime) & (picks.set == "train")].dropna(axis=1, how="all")
    if P.empty:
        return
    cands = [c for c in ["FI-CC", "FI-TC", "FI-CC-G", "FI-TC-G", "FI-CC-p256", "FI-TC-p256", "FI-CC-G-p256",
                         "FI-TC-G-p256", "FA2", "FA2-paged256", "FA3", "FI-R-FA2", "FI-R-FA3"] if c in P.columns]
    heads = ["MHA", "GQA-4", "GQA-8"]
    fig, axes = plt.subplots(len(dists), 3, figsize=(11, 3.3 * len(dists)), squeeze=False)
    cmap = ListedColormap([kcol(c) for c in cands])
    for i, dist in enumerate(dists):
        for j, h in enumerate(heads):
            ax = axes[i, j]
            S = P[(P.dist == dist) & (P.heads == h)]
            if S.empty:
                ax.axis("off")
                continue
            # per cell: kernel with the lowest geomean time over seeds; text = speedup over SGLang default
            bss = sorted(S.batch_size.unique())
            lls = sorted(S.mean_len_target.unique())
            M = np.full((len(lls), len(bss)), np.nan)
            for (bs, L), g in S.groupby(["batch_size", "mean_len_target"]):
                gm = np.exp(np.log(g[cands].astype(float)).mean())
                best = gm.idxmin()
                base = g["pick|SGLang default"].iloc[0]
                M[lls.index(L), bss.index(bs)] = cands.index(best)
                sp = gm[base] / gm[best]
                ax.text(bss.index(bs), lls.index(L), f"{sp:.2f}", ha="center", va="center", fontsize=6.5,
                        color="#191919")
            ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=len(cands) - 0.5, aspect="auto", origin="lower", alpha=0.75)
            ax.set_xticks(range(len(bss)), bss, fontsize=7)
            ax.set_yticks(range(len(lls)), lls, fontsize=7)
            ax.set_title(f"{h}, {dist}", fontsize=9)
            if i == len(dists) - 1:
                ax.set_xlabel("batch size", fontsize=8)
            if j == 0:
                ax.set_ylabel("mean length", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=kcol(c), alpha=0.75) for c in cands]
    fig.legend(handles, cands, loc="upper center", ncol=len(cands), fontsize=8, frameon=False)
    fig.suptitle(f"Fastest kernel per workload ({regime}, training grid); number = speedup of that kernel "
                 f"over the SGLang default", fontsize=9, y=0.005, va="bottom", color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(out, f"fig_best_{regime}.png"), dpi=150)
    plt.close(fig)


def bars(ev, out):
    E = ev[ev.set == "test_all"]
    regs = list(E.regime.unique())
    nc = 4
    nr = -(-len(regs) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(13, 4.2 * nr), sharey=False, squeeze=False)
    for a_ in axes.flat[len(regs):]:
        a_.axis("off")
    axes = axes.flat
    for ax, r in zip(axes, regs):
        S = E[E.regime == r]
        keep = [p for p in S.policy if p.startswith(("best static", "hand", "tree", "guarded", "log-linear", "GBT", "oracle"))]
        keep = ["always FA3"] * ("always FA3" in set(S.policy)) + keep
        S = S.set_index("policy").loc[keep]
        y = S.gm_speedup_vs_sglang.values
        cols = ["#666666" if p == "oracle" else PAL[0] if p == "guarded tree" else "#84b9f3" if p.startswith("tree")
                else "#c8c8c8" for p in keep]
        ax.bar(range(len(keep)), y, color=cols, width=0.7)
        for i, v in enumerate(y):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
        ax.axhline(1.0, color="#191919", lw=0.8)
        ax.set_xticks(range(len(keep)), [k.replace(" cost model", "").replace("best static ", "static ") for k in keep],
                      rotation=60, ha="right", fontsize=6.5)
        lo = min(0.9, y.min() - 0.03)
        ax.set_ylim(lo, max(y) * 1.04)
        ax.set_title(r, fontsize=8)
        style(ax)
    for i in range(0, len(regs), nc):
        axes[i].set_ylabel("geomean speedup vs SGLang default\n(held-out workloads)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_speedup_bars.png"), dpi=150)
    plt.close(fig)


def regret_cdf(picks, out):
    regs = list(picks.regime.unique())
    nc = 4
    nr = -(-len(regs) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(13, 3.4 * nr), sharey=True, squeeze=False)
    for a_ in axes.flat[len(regs):]:
        a_.axis("off")
    axes = axes.flat
    for ax, r in zip(axes, regs):
        P = picks[(picks.regime == r) & (picks.set != "train")].dropna(axis=1, how="all")
        cands = [c for c in P.columns if not c.startswith("pick|") and c in
                 ("FI-CC", "FI-TC", "FI-CC-G", "FI-TC-G", "FI-CC-p256", "FI-TC-p256", "FI-CC-G-p256", "FI-TC-G-p256",
                  "FA2", "FA2-paged256", "FA3", "FI-R-FA2", "FI-R-FA3")]
        T = P[cands].astype(float)
        to = T.min(1)
        tree = "pick|guarded tree"
        for nm, col, ls in [("pick|SGLang default", "#666666", "--"), (tree, PAL[0], "-"),
                            ([c for c in P.columns if c.startswith("pick|best static")][0], PAL[1], ":")]:
            tp = np.array([T.iloc[i][P[nm].iloc[i]] for i in range(len(P))])
            rg = np.sort(tp / to.values)
            ax.plot(rg, np.arange(1, len(rg) + 1) / len(rg), color=col, ls=ls, lw=1.6,
                    label=nm.replace("pick|", ""))
        ax.set_xscale("log")
        ax.set_xlim(1, 2.5)
        ax.set_xticks([1, 1.1, 1.25, 1.5, 2, 2.5], ["1", "1.1", "1.25", "1.5", "2", "2.5"])
        ax.minorticks_off()
        ax.set_title(r, fontsize=8)
        ax.set_xlabel("time / oracle time", fontsize=8)
        style(ax)
        ax.legend(fontsize=6, frameon=False, loc="lower right")
    for i in range(0, len(regs), nc):
        axes[i].set_ylabel("fraction of held-out workloads\n(x clipped at 2.5)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_regret_cdf.png"), dpi=150)
    plt.close(fig)


BINS = [0, 4, 16, 64, 128, 256]
BLAB = ["1-4", "5-16", "17-64", "65-128", "129-256"]


def sim_table(S):
    """Mean step latency per batch-size bin and overall, per policy (ms)."""
    pols = [c[:-3] for c in S.columns if c.endswith("|us")]
    S = S.copy()
    S["bin"] = pd.cut(S.batch_size, BINS, labels=BLAB)
    t = S.groupby("bin", observed=True)[[p + "|us" for p in pols]].mean() / 1e3
    t.loc["all steps"] = S[[p + "|us" for p in pols]].mean() / 1e3
    t.columns = pols
    t = t.T
    t["n_steps"] = None
    return t, S.groupby("bin", observed=True).size()


def sim(res, out):
    for p in sorted(q for q in glob.glob(os.path.join(res, "sim_*.csv")) if "sim_table" not in q):
        S = pd.read_csv(p)
        tag = os.path.basename(p)[4:-4]
        t, n = sim_table(S)
        t = t.drop(columns="n_steps")
        t.to_csv(os.path.join(out, f"sim_table_{tag}.csv"))
        sfx = "-p256" if "p256" in tag else ""
        base = {"E": f"E:FI-TC{sfx}", "G": f"G:FI-TC-G{sfx}"}  # SGLang default for GQA-4 (Llama-3.1-8B)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
        for ax, mode in zip(axes, ["E", "G"]):
            pols = [k for k in t.index if k.startswith(mode + ":") and k != base[mode]]
            cols = list(t.columns)
            x = np.arange(len(cols))
            wdt = 0.8 / max(1, len(pols))
            for i, k in enumerate(pols):
                sp = t.loc[base[mode]] / t.loc[k]
                col = PAL[0] if "Adaptive" in k else ["#c8c8c8", "#a0a0a0", "#7a7a7a", "#d9b38c", "#b0c4de"][i % 5]
                ax.bar(x - 0.4 + wdt * (i + 0.5), sp.values, wdt, color=col, label=k)
            ax.axhline(1.0, color="#191919", lw=0.8)
            ax.set_xticks(x, [f"{c}\n(n={n.get(c, len(S))})" for c in cols], fontsize=7)
            ax.set_xlabel("batch size of the step", fontsize=8)
            ymax = max((t.loc[base[mode]] / t.loc[k]).max() for k in pols)
            if ymax > 2.5:
                ax.set_yscale("log")
                ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
                ax.minorticks_off()
            else:
                ymin = min((t.loc[base[mode]] / t.loc[k]).min() for k in pols)
                ax.set_ylim(min(0.95, ymin - 0.01), ymax + 0.01)
            ax.set_title(("eager" if mode == "E" else "CUDA graph") + f": speedup vs {base[mode]} (SGLang default)",
                         fontsize=8)
            ax.legend(fontsize=6, frameon=False)
            style(ax)
        axes[0].set_ylabel("mean step-latency speedup", fontsize=8)
        fig.suptitle(f"Simulated Llama-3.1-8B decode steps ({tag}); serving trace, {len(S)} steps", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_sim_{tag}.png"), dpi=150)
        plt.close(fig)


def host(res, out):
    d = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(res, "raw", "*_train_*.csv"))])
    d = d[d.kernel.str.startswith("FI") | d.kernel.isin(["FA2", "FA3", "FA2-paged256"])]
    g = d.groupby(["mode", "kernel"]).agg(launch=("launch_us", "median"), fast=("launch_fast_us", "median"),
                                           plan=("plan_us", "median")).reset_index()
    g = g[g.kernel.isin(["FI-CC", "FI-TC", "FI-CC-G", "FI-TC-G", "FI-R-FA2", "FI-R-FA3", "FA2", "FA3"])]
    g["label"] = g["mode"] + " " + g.kernel
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.launch, 0.38, color="#c8c8c8", label="stock run()")
    ax.bar(x + 0.2, g.fast, 0.38, color=PAL[0], label="low-overhead path")
    for i, (a, b) in enumerate(zip(g.launch, g.fast)):
        ax.text(i - 0.2, a, f"{a:.0f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(i + 0.2, b, f"{b:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, g.label, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("host time per call (us, median)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_launch_overhead.png"), dpi=150)
    plt.close(fig)
    g.to_csv(os.path.join(out, "launch_overhead.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/adaptive")
    a = ap.parse_args()
    ev = pd.read_csv(os.path.join(a.res, "dispatch_eval.csv"))
    picks = pd.read_csv(os.path.join(a.res, "dispatch_picks.csv"))
    for r in picks.regime.unique():
        heatmaps(picks, r, a.res)
    bars(ev, a.res)
    regret_cdf(picks, a.res)
    host(a.res, a.res)
    sim(a.res, a.res)


if __name__ == "__main__":
    main()
