"""
Analysis + figures for the agent-workload study. Reads results/agent/grid*.csv, writes
results/agent/summary_*.csv and results/agent/figures/*.png.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa
import numpy as np  # noqa
import pandas as pd  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "agent")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
CFG_COLS = ["grid", "gen", "T", "r", "bs", "depth", "b", "dist", "heads", "seed", "qo", "P", "n", "G", "suffix_mean"]

# palette (dataviz reference instance): diverging red <-> gray <-> blue; categorical in fixed order
RED, GRAY, BLUE = "#ec4647", "#efefef", "#257de0"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
DIV = LinearSegmentedColormap.from_list("div", [RED, GRAY, BLUE])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 9, "axes.titlecolor": INK, "figure.dpi": 150})


def load():
    fs = [f for f in glob.glob(os.path.join(RES, "grid*.csv")) if "smoke" not in f]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for c in CFG_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["cfg"] = ["|".join(map(str, t)) for t in df[CFG_COLS].itertuples(index=False)]
    df = df[df["ok"] == True]  # noqa
    return df


def per_config(df, metric="kernel_us"):
    """One row per config with the times of the variant families."""
    out = []
    for cfg, g in df.groupby("cfg"):
        t = dict(zip(g["variant"], g[metric]))
        plan = dict(zip(g["variant"], g["plan_us"]))
        c = g.iloc[0]
        row = {k: c[k] for k in CFG_COLS}
        row.update({k: c[k] for k in c.index if k.startswith("w_")})
        decode = pd.isna(c["qo"]) or c["qo"] == 1
        fk = ("FI-flat-cc", "FI-flat-tc") if decode else ("FI-flat-fa2", "FI-flat-fa3")

        def mn(keys):
            v = [t[k] for k in keys if k in t]
            return min(v) if v else np.nan

        def argmn(keys):
            v = [(t[k], k) for k in keys if k in t]
            return min(v)[1] if v else None
        ml_stock = [k for k in t if k.startswith("FI-ML-") and not k.endswith("-fa2")]
        ml_fa2 = [k for k in t if k.startswith("FI-ML-") and k.endswith("-fa2")]
        ml_full = max(ml_stock, key=lambda k: int(k.split("-")[2]), default=None)
        ours_all = [k for k in t if k.startswith("OURS-all-")]
        ours_all_fa2 = [k for k in ours_all if k.startswith("OURS-all-fa2")]
        ours = [k for k in t if k.startswith("OURS-")]
        row.update(
            flat=mn(fk), flat_cc=t.get(fk[0], np.nan), flat_tc=t.get(fk[1], np.nan), flat_kind=argmn(fk),
            flatdup=t.get("FI-flatdup-cc", np.nan),
            fa3_padded=t.get("FA3-padded", np.nan), fa2_paged=t.get("FA2-paged", np.nan),
            fa=mn(["FA3-padded", "FA2-paged"]),
            ml_stock_full=t.get(ml_full, np.nan) if ml_full else np.nan,
            ml_stock=mn(ml_stock), ml_fa2=mn(ml_fa2),
            ours_all=mn(ours_all_fa2), ours_all_any=mn(ours_all), ours_best=mn(ours), ours_best_name=argmn(ours),
            plan_flat=min([plan[k] for k in fk if k in plan], default=np.nan),
            plan_ml=plan.get(ml_full, np.nan) if ml_full else np.nan,
            plan_ours=min([plan[k] for k in ours_all_fa2], default=np.nan),
        )
        allk = list(t)
        row["oracle"] = min(t.values())
        row["oracle_name"] = min((v, k) for k, v in t.items())[1]
        out.append(row)
    return pd.DataFrame(out)


def heat(ax, M, xl, yl, title, vmin=0.25, vmax=4.0, fmt="{:.2f}"):
    im = ax.imshow(M, cmap=DIV, norm=LogNorm(vmin=vmin, vmax=vmax), aspect="auto", origin="lower")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(xl)), xl)
    ax.set_yticks(range(len(yl)), yl)
    ax.set_title(title)
    return im


def fig_ratio_bs(pc):
    A = pc[pc.grid == "A"]
    for T in sorted(A["T"].dropna().unique()):
        for dist in ("skewed", "constant"):
            fams = [("ml_stock", "FlashInfer cascade\n(stock wrapper, auto=FA3 template)"),
                    ("ml_fa2", "FlashInfer cascade\n(FA2 template forced)"),
                    ("ours_all", "Ours: fused cascade\n(1 shared launch + decode + merge)")]
            heads = [h for h in ("GQA4", "MHA") if ((A.heads == h) & (A["T"] == T)).any()]
            fig, axes = plt.subplots(len(heads), 3, figsize=(11, 3.6 * len(heads)), squeeze=False)
            fig.subplots_adjust(hspace=0.55, wspace=0.25)
            for i, h in enumerate(heads):
                d = A[(A["T"] == T) & (A.dist == dist) & (A.heads == h) & (A.r > 0)]
                rs = sorted(d.r.unique())
                bss = sorted(d.bs.unique())
                for j, (col, nm) in enumerate(fams):
                    M = np.full((len(rs), len(bss)), np.nan)
                    for _, row in d.iterrows():
                        M[rs.index(row.r), bss.index(row.bs)] = row.flat / row[col]
                    im = heat(axes[i, j], M, [str(int(b)) for b in bss], [str(r) for r in rs],
                              f"{h}: {nm}")
                    axes[i, j].set_xlabel("batch size")
                    if j == 0:
                        axes[i, j].set_ylabel("shared-prefix ratio")
            fig.suptitle(f"Kernel-time speedup over the best single-format FlashInfer decode (flat, cc/tc), "
                         f"depth-1 tree, mean context {int(T)} tokens, {dist} unique lengths  (>1: blue = faster)",
                         fontsize=9, color=INK)
            fig.colorbar(im, ax=axes, shrink=0.6, label="speedup vs flat (log scale)")
            fig.savefig(os.path.join(FIG, f"heat_ratio_bs_T{int(T)}_{dist}.png"), bbox_inches="tight")
            plt.close(fig)


def fig_depth_branch(pc):
    Bd = pc[pc.grid == "B"]
    for (bs, h), d0 in Bd.groupby(["bs", "heads"]):
        fams = [("ml_stock_full", "FI cascade, all levels\n(stock)"), ("ml_fa2", "FI cascade, best\n#levels, FA2"),
                ("ours_all", "Ours fused,\nall nodes"), ("ours_best", "Ours, best plan\n(node subset/template)")]
        rows = sorted(d0.r.unique())
        fig, axes = plt.subplots(len(rows) * 2, 4, figsize=(12, 3.3 * 2 * len(rows)), squeeze=False)
        fig.subplots_adjust(hspace=0.75, wspace=0.3)
        for ri, r in enumerate(rows):
            for di, dist in enumerate(("constant", "skewed")):
                d = d0[(d0.r == r) & (d0.dist == dist)]
                depths = sorted(d.depth.unique())
                brs = sorted(set(int(b) for b in d.b.unique() if b < bs) | {0})
                for j, (col, nm) in enumerate(fams):
                    M = np.full((len(depths), len(brs)), np.nan)
                    for _, row in d.iterrows():
                        bi = 0 if row.depth == 1 else brs.index(int(row.b))
                        M[depths.index(row.depth), bi] = row.flat / row[col]
                    ax = axes[ri * 2 + di, j]
                    im = heat(ax, M, ["-" if b == 0 else str(b) for b in brs], [str(int(x)) for x in depths],
                              f"{nm}  [r={r}, {dist}]")
                    ax.set_xlabel("branching factor per level")
                    if j == 0:
                        ax.set_ylabel("tree depth (shared levels)")
        fig.suptitle(f"Speedup over flat FlashInfer decode vs tree depth and branching, batch {int(bs)}, {h}, "
                     f"mean context 4096", fontsize=9, color=INK)
        fig.colorbar(im, ax=axes, shrink=0.5, label="speedup vs flat (log scale)")
        fig.savefig(os.path.join(FIG, f"heat_depth_branch_bs{int(bs)}_{h}.png"), bbox_inches="tight")
        plt.close(fig)


def fig_pargen(pc):
    C = pc[pc.grid == "C"]
    if C.empty:
        return
    heads = sorted(C.heads.unique())
    bss = sorted(C.bs.unique())
    fig, axes = plt.subplots(len(heads), len(bss), figsize=(4.2 * len(bss), 3 * len(heads)), squeeze=False)
    for i, h in enumerate(heads):
        for j, bs in enumerate(bss):
            ax = axes[i, j]
            d = C[(C.heads == h) & (C.bs == bs)]
            for k, P in enumerate(sorted(d.P.unique())):
                e = d[d.P == P].sort_values("n")
                ax.plot(e.n, e.flat / e.ours_all, "-o", color=CAT[k], lw=2, ms=4, label=f"ours, prompt {int(P)}")
                ax.plot(e.n, e.flat / e.ml_stock, "--", color=CAT[k], lw=1.2, alpha=0.8, label=f"stock cascade, {int(P)}")
            ax.axhline(1, color="#c2c2c2", lw=1)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("parallel samples per prompt (n)")
            ax.set_ylabel("speedup vs flat decode")
            ax.set_title(f"{h}, batch {int(bs)} (= G prompts x n)")
            ax.grid(color=GRID, lw=0.5)
            if i == 0 and j == 0:
                ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Parallel generation (paper Sec. 4.4 setting) at kernel level: G prompts x n samples, "
                 "unique suffix mean 256 (skewed)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pargen_speedup.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    df = load()
    for metric in ("kernel_us", "graph_us"):
        pc = per_config(df, metric)
        pc.to_csv(os.path.join(RES, f"summary_per_config_{metric}.csv"), index=False)
    pc = per_config(df, "kernel_us")
    fig_ratio_bs(pc)
    fig_depth_branch(pc)
    fig_pargen(pc)
    print("configs:", len(pc))
    pc["sp_ours"] = pc.flat / pc.ours_all
    pc["sp_ml"] = pc.flat / pc.ml_stock
    pc["sp_mlfa2"] = pc.flat / pc.ml_fa2
    print(pc.groupby(["grid", "heads"])[["sp_ours", "sp_ml", "sp_mlfa2"]].describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
