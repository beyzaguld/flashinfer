"""
Tables (markdown) + regime / selector figures for AGENT_SUMMARY.md.
Run after analyze.py (needs summary_per_config_kernel_us.csv) and after the SEL run (gridSEL_*.csv).
Writes results/agent/tables.md, results/agent/selector_eval.csv, figures/regime_map.png, figures/selector_*.png
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa
import numpy as np  # noqa
import pandas as pd  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as AN  # noqa
import costmodel as CM  # noqa

RES, FIG = AN.RES, AN.FIG
CAT, INK, INK2, GRIDC = AN.CAT, AN.INK, AN.INK2, AN.GRID
HK = {"GQA4": 8, "MHA": 32, "GQA8": 2}
NL = 32  # layers of Llama-3.1-8B: one plan() per decode step, one kernel call per layer
out = []


def gm(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else float("nan")


def md(df, floatfmt="{:.2f}"):
    cols = list(df.columns)
    s = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return s


def section(title, text):
    out.append(f"\n### {title}\n\n{text}\n")


def main():
    pc = pd.read_csv(os.path.join(RES, "summary_per_config_kernel_us.csv"))
    dec = pc[pc.grid.isin(["A", "B", "C", "T"])].copy()
    dec = dec[dec.w_n_nodes > 0]

    # ---- T1 overview
    rows = []
    for (g, h), d in dec.groupby(["grid", "heads"]):
        rows.append(dict(grid=g, heads=h, configs=len(d),
                         FA_best=gm(d.flat / d.fa), FI_cascade_stock=gm(d.flat / d.ml_stock),
                         FI_cascade_FA2=gm(d.flat / d.ml_fa2), ours_all=gm(d.flat / d.ours_all),
                         ours_best=gm(d.flat / d.ours_best), oracle=gm(d.flat / d.oracle),
                         ours_all_win=f"{(d.flat / d.ours_all > 1.05).mean() * 100:.0f}%",
                         ours_all_loss=f"{(d.flat / d.ours_all < 0.95).mean() * 100:.0f}%",
                         max_ours=float((d.flat / d.ours_all).max()), min_ours=float((d.flat / d.ours_all).min())))
    section("T1. Geometric-mean kernel-time speedup over the best flat FlashInfer decode (cc/tc), per grid",
            "Grids: A = shared ratio x batch (depth 1), B = depth x branching, C = parallel generation (G prompts x n), "
            "T = random agent traces (all seeds). win/loss = share of configs where ours_all is >5% faster / slower than flat.\n\n"
            + md(pd.DataFrame(rows)))

    # ---- T2 L2 reuse / memory layout
    A = pc[(pc.grid == "A") & (pc.heads == "GQA4") & (pc["T"] == 4096) & (pc.dist == "constant") & (pc.bs.isin([16, 64, 256]))]
    t2 = A[["bs", "r", "flat_cc", "flat_tc", "flatdup", "fa3_padded", "fa2_paged", "ml_stock", "ml_fa2", "ours_all"]].sort_values(["bs", "r"])
    section("T2. Absolute kernel times (us), GQA-4, depth 1, mean context 4096, constant unique lengths",
            "flatdup = same flat decode but every request has a private copy of the prefix pages (no L2 sharing). "
            "fa3_padded = FA3 on a contiguous padded cache (prefix duplicated), fa2_paged = FA2 paged-256 with prefix blocks shared.\n\n"
            + md(t2.assign(r=t2.r.map(lambda x: f"{x:.2f}"), bs=t2.bs.astype(int)), "{:.1f}"))

    # ---- T3 depth effect: ours vs FlashInfer multi-level (FA2 template) at full depth
    raw = AN.load()
    B = raw[raw.grid == "B"]
    rows = []
    for (h, r_, dep), d in B.groupby(["heads", "r", "depth"]):
        ratios, ratios_stock = [], []
        for cfg, g in d.groupby("cfg"):
            t = dict(zip(g.variant, g.kernel_us))
            full = f"FI-ML-{int(dep) + 1}"
            ours = min([t[k] for k in t if k.startswith("OURS-all-fa2")], default=np.nan)
            if full + "-fa2" in t:
                ratios.append(t[full + "-fa2"] / ours)
            if full in t:
                ratios_stock.append(t[full] / ours)
        rows.append(dict(heads=h, r=r_, depth=int(dep), configs=len(ratios), launches_FI=int(dep) + 1,
                         ours_vs_FI_ML_FA2=gm(ratios), ours_vs_FI_ML_stock=gm(ratios_stock)))
    section("T3. Fused single-launch cascade vs FlashInfer's multi-level wrapper at the same plan (all tree levels), grid B",
            "Ratio = FlashInfer MultiLevelCascade time / ours (both materialize every tree node), geometric mean over branching factors, batch sizes and skews.\n\n"
            + md(pd.DataFrame(rows)))

    # ---- T4 parallel generation
    C = pc[(pc.grid == "C")].copy()
    ev = pd.read_csv(os.path.join(RES, "model_eval.csv"))
    selt = {}
    for cfg, g in ev.groupby("cfg"):
        selt[cfg] = g.time_us.values[np.argmin(g.pred_us.values)]
    pc_cfg = ["|".join(map(str, t)) for t in pc[AN.CFG_COLS].itertuples(index=False)]
    pc["sel_insample"] = [selt.get(k, np.nan) for k in pc_cfg]
    C = pc[(pc.grid == "C")].copy()
    C["sel_x"] = C.flat / C.sel_insample
    # pargen figure with the model-selected plan
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, bs in zip(axes, (16, 64)):
        d = C[(C.heads == "GQA4") & (C.bs == bs)]
        for k, P_ in enumerate(sorted(d.P.unique())):
            e = d[d.P == P_].sort_values("n")
            ax.plot(e.n, e.flat / e.ours_all, "--", color=CAT[k], lw=1.2, label=f"ours, all nodes, prompt {int(P_)}")
            ax.plot(e.n, e.sel_x, "-o", color=CAT[k], lw=2, ms=4, label=f"model-selected plan, prompt {int(P_)}")
        ax.axhline(1, color="#c2c2c2", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("parallel samples per prompt (n)")
        ax.set_ylabel("speedup vs flat decode")
        ax.set_title(f"GQA-4, batch {bs} = G prompts x n")
        ax.grid(color=GRIDC, lw=0.5)
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.suptitle("Parallel generation at kernel level (unique suffix mean 256); selected plan is in-sample (grid C is training data)",
                 fontsize=8.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pargen_selected.png"), bbox_inches="tight")
    plt.close(fig)
    C["ours_all_x"] = C.flat / C.ours_all
    C["ours_best_x"] = C.flat / C.ours_best
    C["stock_x"] = C.flat / C.ml_stock
    t4 = C[C.heads == "GQA4"][["bs", "P", "n", "flat", "stock_x", "ours_all_x", "ours_best_x", "sel_x", "ours_best_name"]].sort_values(["bs", "P", "n"])
    section("T4. Parallel generation (paper Sec. 4.4 setting) at kernel level, GQA-4 (Llama-3.1-8B)",
            "G = bs/n prompts of P tokens, n samples each, unique suffix mean 256 (skewed). Speedups vs flat decode (x). "
            "ours_best = best of all our plans (incl. the n_v>=2 threshold plans and FA3 template); sel_x = plan chosen by the cost model among the measured candidates (in-sample).\n\n" + md(t4))

    # ---- T5 plan overhead
    rows = []
    for (g, h), d in dec.groupby(["grid", "heads"]):
        step_flat = d.plan_flat + NL * d.flat
        step_ours = d.plan_ours + NL * d.ours_all
        step_ml = d.plan_ml + NL * d.ml_stock
        rows.append(dict(grid=g, heads=h, plan_flat_us=d.plan_flat.median(), plan_ours_us=d.plan_ours.median(),
                         plan_FI_ML_stock_us=d.plan_ml.median(),
                         kernel_speedup_ours=gm(d.flat / d.ours_all), step_speedup_ours=gm(step_flat / step_ours),
                         step_speedup_FI_ML=gm(step_flat / step_ml)))
    section("T5. Host plan() overhead and per-decode-step cost (plan once + 32 layers x kernel)",
            md(pd.DataFrame(rows)))

    # ---- T6b skew of unique lengths
    A = pc[(pc.grid == "A") & (pc.r > 0)]
    rows = []
    for (h, T_, dist), d in A.groupby(["heads", "T", "dist"]):
        rows.append(dict(heads=h, T=int(T_), dist=dist, configs=len(d),
                         ours_all_vs_flat=gm(d.flat / d.ours_all), FI_flat_vs_FA2_paged=gm(d.fa2_paged / d.flat),
                         FI_flat_vs_FA3_padded=gm(d.fa3_padded / d.flat),
                         tc_vs_cc_flat=gm(d.flat_cc / d.flat_tc)))
    section("T6b. Effect of unique-length skew (grid A, r > 0)",
            "FI_flat_vs_FA2_paged > 1 means FlashInfer's flat (load-balanced) decode is faster than FA2 paged on the same shared-block cache.\n\n"
            + md(pd.DataFrame(rows)))

    # ---- T6 append mode
    P = pc[pc.grid == "P"].copy()
    P["stock_x"] = P.flat / P.ml_stock
    P["FI_ML_FA2_x"] = P.flat / P.ml_fa2
    P["ours_x"] = P.flat / P.ours_all_any
    P["ours_best_x"] = P.flat / P.ours_best
    t6 = P[["qo", "r", "bs", "depth", "dist", "flat", "flat_kind", "stock_x", "FI_ML_FA2_x", "ours_x", "ours_best_x"]].sort_values(["qo", "depth", "r", "bs"])
    section("T6. Append / multi-turn prefill (qo new tokens per request) with shared prefix, GQA-4",
            "flat = best of FlashInfer paged prefill FA2/FA3 template.\n\n" + md(t6))

    # ---- regime map figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    dec["sel_insample"] = pc.loc[dec.index, "sel_insample"]
    for ax, (col, nm) in zip(axes, (("ours_all", "ours, all nodes materialized (always cascade)"),
                                    ("sel_insample", "plan chosen by the cost model (flat or cascade)"))):
        for k, h in enumerate(["GQA4", "MHA", "GQA8"]):
            d = dec[dec.heads == h]
            x = d.w_redundant_tok * 4 * HK[h] * 128 / 1e6
            ax.scatter(x, d.flat / d[col], s=10, color=CAT[k], alpha=0.65, label=h, edgecolors="none")
        ax.axhline(1, color="#c2c2c2", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("redundant KV reads of the flat plan per layer [MB]\n(sum over shared nodes of (n_v - 1) x node KV bytes)")
        ax.set_ylabel("speedup vs flat decode")
        ax.set_title(nm)
        ax.grid(color=GRIDC, lw=0.5)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Where composable formats pay off: all decode configs of grids A, B, C, T", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "regime_map.png"), bbox_inches="tight")
    plt.close(fig)

    # ---- model fit figure
    ev_path = os.path.join(RES, "model_eval.csv")
    if os.path.exists(ev_path):
        ev = pd.read_csv(ev_path)
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
        for ax, s in zip(axes, ("train", "test")):
            e = ev[ev.set == s]
            for k, kind in enumerate(("cc", "tc")):
                f = e[e.kind == kind]
                ax.scatter(f.time_us, f.pred_us, s=6, alpha=0.5, color=CAT[k], label=f"remainder kernel {kind}", edgecolors="none")
            lim = [5, e.time_us.max() * 1.3]
            ax.plot(lim, lim, color="#c2c2c2", lw=1)
            ax.set_xscale("log"); ax.set_yscale("log")
            ape = (np.abs(e.pred_us - e.time_us) / e.time_us)
            ax.set_title(f"{s}: {len(e)} plans, MAPE {ape.mean() * 100:.1f}%, median {ape.median() * 100:.1f}%")
            ax.set_xlabel("measured kernel time [us]"); ax.set_ylabel("predicted [us]")
            ax.grid(color=GRIDC, lw=0.5)
        axes[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "costmodel_fit.png"), bbox_inches="tight")
        plt.close(fig)
        coef = pd.read_csv(os.path.join(RES, "costmodel_coefficients.csv"))
        section("T7. Fitted cost-model coefficients (physical units)",
                "us/MB of KV per layer: 1/(value) = effective bandwidth (0.65 us/MB = 1.5 TB/s). Redundant re-reads (served from L2) are much cheaper than distinct reads.\n\n"
                + md(coef, "{:.4f}"))

    # ---- selector evaluation
    sel_files = glob.glob(os.path.join(RES, "gridSEL_*.csv"))
    if sel_files:
        S = pd.concat([pd.read_csv(f) for f in sel_files])
        S = S[S.ok == True]  # noqa
        p1 = raw[raw.grid == "T"]
        p1_or = p1.groupby(["seed", "heads"]).kernel_us.min()
        p1_plan = p1.groupby(["seed", "heads"])
        recs = []
        for (seed, h), g in S.groupby(["seed", "heads"]):
            t = dict(zip(g.variant, g.kernel_us))
            pl = dict(zip(g.variant, g.plan_us))
            mlk = [k for k in t if k.startswith("FI-ML-") and not k.endswith("fa2")]
            ml_full = max(mlk, key=lambda k: int(k.split("-")[2]), default=None)
            mlf = [k for k in t if k.startswith("FI-ML-") and k.endswith("fa2")]
            ml_fa2_full = max(mlf, key=lambda k: int(k.split("-")[2]), default=None)
            nodes = int(g.w_n_nodes.iloc[0])
            pol = {
                "flat-cc": "FI-flat-cc", "flat-tc": "FI-flat-tc",
                "FA (best of FA3-padded, FA2-paged)": None,
                "FI cascade stock (all levels)": ml_full if nodes else "FI-flat-tc",
                "FI cascade FA2 (all levels)": ml_fa2_full if nodes else "FI-flat-tc",
                "ours, all nodes (fa2-tc)": "OURS-all-fa2-tc" if nodes else "FI-flat-tc",
                "ours, all nodes (fa2-cc)": "OURS-all-fa2-cc" if nodes else "FI-flat-cc",
                "selector (traces+grids model)": "SEL-costmodel",
                "selector (grids-only model)": "SEL-costmodel_grids",
            }
            rec = dict(seed=seed, heads=h, bs=int(g.w_bs.iloc[0]), nodes=nodes, shared_ratio=g.w_shared_ratio.iloc[0])
            orc = min(min(t.values()), p1_or.get((seed, h), np.inf))
            rec["oracle"] = orc
            rec["oracle_run"] = min(t.values())
            for p, k in pol.items():
                if k is None:
                    rec[p] = min([t[x] for x in ("FA3-padded", "FA2-paged") if x in t], default=np.nan)
                    rec[p + "|plan"] = 0.0
                else:
                    rec[p] = t.get(k, np.nan)
                    rec[p + "|plan"] = pl.get(k, np.nan)
            rec["flat-best"] = min(t["FI-flat-cc"], t["FI-flat-tc"])
            rec["sel_nM"] = g[g.variant == "SEL-costmodel"]["i_sel_nM"].iloc[0] if "i_sel_nM" in g else np.nan
            rec["sel_us"] = g[g.variant == "SEL-costmodel"]["i_sel_us"].iloc[0] if "i_sel_us" in g else np.nan
            recs.append(rec)
        E = pd.DataFrame(recs)
        E.to_csv(os.path.join(RES, "selector_eval.csv"), index=False)
        pols = ["flat-cc", "flat-tc", "FA (best of FA3-padded, FA2-paged)", "FI cascade stock (all levels)",
                "FI cascade FA2 (all levels)", "ours, all nodes (fa2-cc)", "ours, all nodes (fa2-tc)",
                "selector (grids-only model)", "selector (traces+grids model)"]
        rows = []
        for h, e in E.groupby("heads"):
            for p in pols:
                v = e[p]
                rows.append(dict(heads=h, traces=len(e), policy=p,
                                 speedup_vs_flat_tc=gm(e["flat-tc"] / v),
                                 speedup_vs_flat_best=gm(e["flat-best"] / v),
                                 worst_vs_flat_best=float((e["flat-best"] / v).min()),
                                 regret_gmean=f"{(gm(v / e.oracle) - 1) * 100:.1f}%",
                                 regret_p90=f"{(np.nanpercentile(v / e.oracle, 90) - 1) * 100:.1f}%",
                                 within5pct_of_oracle=f"{((v / e.oracle) <= 1.05).mean() * 100:.0f}%",
                                 step_speedup_vs_flat_tc=gm((e["flat-tc|plan"] + NL * e["flat-tc"]) / (e[p + "|plan"] + NL * v))))
        T = pd.DataFrame(rows)
        T.to_csv(os.path.join(RES, "selector_summary.csv"), index=False)
        section("T8. Selector evaluation on held-out agent traces (confirmation run: the selector chooses online, plan measured)",
                f"GQA-4: seeds 100-299, MHA: seeds 300-359 (never used for fitting). Oracle = fastest of all variants measured for the trace "
                f"(this run + the exploration run with level/threshold plans). Median selector decision time: {E.sel_us.median():.0f} us (Python).\n\n"
                + md(T))
        # figure
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        short = {"flat-cc": "flat cc", "flat-tc": "flat tc", "FA (best of FA3-padded, FA2-paged)": "FA best",
                 "FI cascade stock (all levels)": "FI casc.\nstock", "FI cascade FA2 (all levels)": "FI casc.\nFA2",
                 "ours, all nodes (fa2-cc)": "ours all\n(cc)", "ours, all nodes (fa2-tc)": "ours all\n(tc)",
                 "selector (grids-only model)": "selector\n(grids)", "selector (traces+grids model)": "selector\n(+traces)"}
        for ax, (h, e) in zip(axes, T.groupby("heads")):
            e = e.set_index("policy").loc[pols]
            y = e.speedup_vs_flat_tc.values
            col = [CAT[0] if "selector" in p else ("#9c9c9c" if p.startswith("flat") or p.startswith("FA") else CAT[1]) for p in pols]
            ax.bar(range(len(pols)), y, color=col, width=0.7)
            for i, v in enumerate(y):
                ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK)
            ax.axhline(1, color="#c2c2c2", lw=1)
            ax.set_xticks(range(len(pols)), [short[p] for p in pols], fontsize=6.5)
            ax.set_ylabel("geo-mean speedup vs flat tc")
            ax.set_title(f"{h}: {int(e.traces.iloc[0])} held-out traces")
        fig.suptitle("Policy comparison on held-out agent traces (kernel time per layer)", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "selector_policies.png"), bbox_inches="tight")
        plt.close(fig)
        # regret CDF
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for k, p in enumerate(["flat-tc", "ours, all nodes (fa2-tc)", "FI cascade FA2 (all levels)",
                               "FI cascade stock (all levels)", "selector (traces+grids model)"]):
            v = np.sort((E[p] / E.oracle).values)
            v = v[np.isfinite(v)]
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=CAT[k], lw=2, label=short[p].replace("\n", " "))
        ax.set_xscale("log")
        ax.set_xlabel("time / oracle time (1 = optimal)")
        ax.set_ylabel("fraction of traces")
        ax.grid(color=GRIDC, lw=0.5)
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("Regret distribution, all held-out traces (GQA-4 + MHA)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "selector_regret_cdf.png"), bbox_inches="tight")
        plt.close(fig)

    open(os.path.join(RES, "tables.md"), "w").write("".join(out))
    print("".join(out))


if __name__ == "__main__":
    main()
