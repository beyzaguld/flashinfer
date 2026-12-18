"""Final Fig.7-style comparison: paper vs ours, (a) at the SLO-selected rate, (b) at matched moderate rates.
Reads results/exp2/exp2_by_rate.csv + exp2_operating_points.csv written by exp2_analyze.py."""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/gpfs/projects/etur76/flashinfer-repro"
OUT = f"{ROOT}/results/exp2"; FIG = f"{OUT}/figures"
PAPER = {("sharegpt", "triton"): (21.7, 49.2), ("sharegpt", "flashinfer"): (13.5, 38.8),
         ("variable", "triton"): (29.6, 61.8), ("variable", "flashinfer"): (9.1, 53.2)}
MATCHED = {"sharegpt": [4, 8, 12], "variable": [2, 4, 6]}
agg = pd.read_csv(f"{OUT}/exp2_by_rate.csv"); op = pd.read_csv(f"{OUT}/exp2_operating_points.csv")
rows = []
for var in ["noradix", "ctx4096", "default"]:
    for ds in ["sharegpt", "variable"]:
        for be in ["triton", "flashinfer"]:
            p = PAPER[(ds, be)]
            o = op[(op.cfg == "sglang") & (op.variant == var) & (op.dataset == ds) & (op.backend == be)]
            r = dict(variant=var, dataset=ds, backend=be, paper_itl=p[0], paper_ttft=p[1])
            if len(o):
                o = o.iloc[0]; r.update(slo_rate=o.max_rate_under_slo, slo_itl=o.median_itl_ms, slo_ttft=o.median_ttft_ms, slo_p99ttft=o.p99_ttft_ms)
            for rate in MATCHED[ds]:
                g = agg[(agg.cfg == "sglang") & (agg.variant == var) & (agg.dataset == ds) & (agg.backend == be) & (agg.rate == rate)]
                if len(g):
                    g = g.iloc[0]
                    r[f"itl@{rate}"] = g.median_itl_ms_mean; r[f"ttft@{rate}"] = g.median_ttft_ms_mean; r[f"p99ttft@{rate}"] = g.p99_ttft_ms_mean
                    r[f"n@{rate}"] = int(g.median_itl_ms_count)
            rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/exp2_summary_table.csv", index=False)
pd.set_option("display.width", 250); print(T.round(1).to_string())

COL = {"triton": "#d62728", "flashinfer": "#1f77b4"}
for var in ["noradix", "ctx4096"]:
    fig, axs = plt.subplots(2, 2, figsize=(13, 7))
    for i, ds in enumerate(["sharegpt", "variable"]):
        rates = MATCHED[ds]
        for j, (m, lab) in enumerate([("itl", "median ITL (ms)"), ("ttft", "median TTFT (ms)")]):
            ax = axs[i, j]; labels = ["paper\n(H100 SXM,\nP99 TTFT<200ms)"] + [f"ours\n{r:g} req/s" for r in rates] + ["ours\nSLO rule"]
            for b, be in enumerate(["triton", "flashinfer"]):
                t = T[(T.variant == var) & (T.dataset == ds) & (T.backend == be)].iloc[0]
                vals = [t[f"paper_{m}"]] + [t.get(f"{m}@{r}", np.nan) for r in rates] + [t.get(f"slo_{m}", np.nan)]
                x = np.arange(len(vals)) + (b - 0.5) * 0.38
                bars = ax.bar(x, vals, 0.38, color=COL[be], alpha=.9, label=f"SGLang ({be})")
                bars[0].set_hatch("//"); bars[0].set_alpha(.45)
                for xx, v in zip(x, vals):
                    if not np.isnan(v): ax.text(xx, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, fontsize=7)
            sr = T[(T.variant == var) & (T.dataset == ds)][["backend", "slo_rate"]].values
            ax.set_title(f"{ds}: {lab}   (SLO-rule rates: " + ", ".join(f"{b} {r:g}" for b, r in sr) + " req/s)", fontsize=8)
            ax.set_ylabel(lab); ax.grid(axis="y", alpha=.3)
        axs[i, 0].legend(fontsize=8)
    ttl = {"noradix": "default context (131072), radix cache off", "ctx4096": "--context-length 4096, radix cache on"}[var]
    fig.suptitle(f"Fig. 7 reproduction, Llama 3.1 8B Instruct fp16, 1x H100 64GB, SGLang 0.3.4: FlashInfer 0.2.0.post1 vs Triton [{ttl}]", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig7_repro_{var}.png", dpi=140); plt.close(fig)
print("ok")
