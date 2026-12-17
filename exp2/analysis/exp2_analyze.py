"""Summarize exp2 bench_serving outputs and make Fig.7-style figures.
Raw layout: results/exp2/raw/<cfg>__<backend>__<dataset>__<variant>/rate<r>_rep<k>_<jobid>.jsonl
Usage: python exp2_analyze.py [ROOT]"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/gpfs/projects/etur76/flashinfer-repro"
RAW = f"{ROOT}/results/exp2/raw"; OUT = f"{ROOT}/results/exp2"; FIG = f"{OUT}/figures"
os.makedirs(FIG, exist_ok=True)
SLO = 200.0
PAPER = {  # Fig. 7, Llama 3.1 8B, 1xH100 SXM
    ("sharegpt", "triton"): dict(itl=21.7, ttft=49.2), ("sharegpt", "flashinfer"): dict(itl=13.5, ttft=38.8),
    ("variable", "triton"): dict(itl=29.6, ttft=61.8), ("variable", "flashinfer"): dict(itl=9.1, ttft=53.2)}

# bench_serving 0.3.4 writes only a few summary fields to its JSONL (no P99 TTFT), so we parse the
# metrics that run_exp2.sbatch echoes into the job log: "rep R rate X n N : Successful requests: ...;P99 TTFT (ms): ..."
LOGS = f"{ROOT}/logs"
FIELDS = {"Successful requests": "completed", "Benchmark duration (s)": "duration_s", "Request throughput (req/s)": "req_tput",
          "Output token throughput (tok/s)": "out_tok_tput", "Median TTFT (ms)": "median_ttft_ms", "P99 TTFT (ms)": "p99_ttft_ms",
          "Median TPOT (ms)": "median_tpot_ms", "Median ITL (ms)": "median_itl_ms", "P99 ITL (ms)": "p99_itl_ms"}
rows = []
for f in sorted(glob.glob(f"{LOGS}/A_e2_*_*.out")):
    txt = open(f, errors="ignore").read()
    m = re.search(r"^job (\d+) node (\S+) tag (\S+) ", txt, re.M)
    if not m: continue
    job, node, tag = int(m[1]), m[2], m[3]
    parts = tag.split("__")
    if len(parts) < 3 or tag.startswith("debug"): continue
    if not glob.glob(f"{RAW}/{tag}/server_{job}*.log"): continue  # results moved away (crashed / port-clash runs)
    cfg, backend, dataset = parts[:3]; variant = parts[3] if len(parts) > 3 else "default"
    for line in txt.splitlines():
        m = re.match(r"rep (\d+) rate ([\d.]+) n (\d+) : (.*)", line)
        if not m: continue
        rec = dict(cfg=cfg, backend=backend, dataset=dataset, variant=variant, rate=float(m[2]), rep=int(m[1]), job=job, node=node,
                   n=int(m[3]), crashed_before="SERVER_CRASHED" in m[4])
        for k, v in FIELDS.items():
            mm = re.search(re.escape(k) + r": ([\d.]+)", m[4])
            rec[v] = float(mm[1]) if mm else np.nan
        if np.isnan(rec["completed"]): continue  # run still in progress
        rec["errors"] = rec["n"] - rec["completed"]
        rows.append(rec)
runs_all = pd.DataFrame(rows).sort_values(["cfg", "dataset", "variant", "backend", "rate", "rep"])
runs_all["valid"] = (runs_all["errors"] == 0) & (runs_all["completed"] == runs_all["n"])
runs_all.to_csv(f"{OUT}/exp2_runs.csv", index=False)
bad = runs_all[~runs_all["valid"]]
print(f"{len(runs_all)} runs, {len(bad)} invalid (failed requests, e.g. server crash):")
if len(bad): print(bad[["cfg", "backend", "dataset", "variant", "rate", "rep", "job", "n", "completed", "errors"]].to_string())
runs = runs_all[runs_all["valid"]]

key = ["cfg", "dataset", "variant", "backend", "rate"]
runs = runs.assign(tput_ratio=runs["req_tput"] / runs["rate"])
met = ["median_itl_ms", "median_ttft_ms", "p99_ttft_ms", "p99_itl_ms", "median_tpot_ms", "req_tput", "out_tok_tput", "tput_ratio"]
agg = runs.groupby(key)[met].agg(["mean", "std", "count"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index()
agg.to_csv(f"{OUT}/exp2_by_rate.csv", index=False)

# operating point: highest rate whose mean P99 TTFT over repetitions < SLO
sel = []
for (cfg, ds, var, be), g in agg.groupby(["cfg", "dataset", "variant", "backend"]):
    ok = g[g["p99_ttft_ms_mean"] < SLO]
    if ok.empty: continue
    r = ok.sort_values("rate").iloc[-1]
    sel.append(dict(cfg=cfg, dataset=ds, variant=var, backend=be, max_rate_under_slo=r["rate"],
        reps=int(r["median_itl_ms_count"]), median_itl_ms=r["median_itl_ms_mean"], median_itl_std=r["median_itl_ms_std"],
        median_ttft_ms=r["median_ttft_ms_mean"], median_ttft_std=r["median_ttft_ms_std"], p99_ttft_ms=r["p99_ttft_ms_mean"],
        paper_itl_ms=PAPER.get((ds, be), {}).get("itl"), paper_ttft_ms=PAPER.get((ds, be), {}).get("ttft"),
        max_rate_tested=g["rate"].max(), tput_ratio=r["tput_ratio_mean"]))
sel = pd.DataFrame(sel)
sel.to_csv(f"{OUT}/exp2_operating_points.csv", index=False)
print(sel.to_string())

# same-rate comparison flashinfer vs triton
cmp = []
for (cfg, ds, var), g in agg.groupby(["cfg", "dataset", "variant"]):
    p = g.pivot(index="rate", columns="backend", values=["median_itl_ms_mean", "median_ttft_ms_mean", "p99_ttft_ms_mean"])
    if ("median_itl_ms_mean", "triton") not in p.columns or ("median_itl_ms_mean", "flashinfer") not in p.columns: continue
    for rate, r in p.iterrows():
        cmp.append(dict(cfg=cfg, dataset=ds, variant=var, rate=rate,
            itl_triton=r[("median_itl_ms_mean", "triton")], itl_fi=r[("median_itl_ms_mean", "flashinfer")],
            itl_speedup=r[("median_itl_ms_mean", "triton")] / r[("median_itl_ms_mean", "flashinfer")],
            ttft_triton=r[("median_ttft_ms_mean", "triton")], ttft_fi=r[("median_ttft_ms_mean", "flashinfer")],
            ttft_speedup=r[("median_ttft_ms_mean", "triton")] / r[("median_ttft_ms_mean", "flashinfer")],
            p99ttft_triton=r[("p99_ttft_ms_mean", "triton")], p99ttft_fi=r[("p99_ttft_ms_mean", "flashinfer")]))
cmp = pd.DataFrame(cmp); cmp.to_csv(f"{OUT}/exp2_same_rate.csv", index=False)
if len(cmp): print(cmp.round(2).to_string())

COL = {"triton": "#d62728", "flashinfer": "#1f77b4"}
# curves
for (cfg, var), gg in agg.groupby(["cfg", "variant"]):
    dsets = sorted(gg["dataset"].unique())
    fig, axs = plt.subplots(len(dsets), 3, figsize=(14, 3.6 * len(dsets)), squeeze=False)
    for i, ds in enumerate(dsets):
        for be, g in gg[gg["dataset"] == ds].groupby("backend"):
            g = g.sort_values("rate"); c = COL.get(be, "k")
            for j, (m, lab) in enumerate([("median_itl_ms", "median ITL (ms)"), ("median_ttft_ms", "median TTFT (ms)"), ("p99_ttft_ms", "P99 TTFT (ms)")]):
                axs[i, j].errorbar(g["rate"], g[f"{m}_mean"], yerr=g[f"{m}_std"].fillna(0), marker="o", color=c, label=be, capsize=3)
                axs[i, j].set_xlabel("request rate (req/s)"); axs[i, j].set_ylabel(lab); axs[i, j].set_title(f"{ds}: {lab}")
                axs[i, j].grid(alpha=.3)
        axs[i, 2].axhline(SLO, ls="--", color="gray"); axs[i, 2].set_yscale("log")
        axs[i, 0].legend()
    fig.suptitle(f"SGLang 0.3.4, Llama-3.1-8B fp16, 1x H100 64GB ({cfg}, {var})")
    fig.tight_layout(); fig.savefig(f"{FIG}/curves_{cfg}_{var}.png", dpi=130); plt.close(fig)

# Fig.7-style bars, one figure per (cfg, variant)
for (cfg, var), s in (sel.groupby(["cfg", "variant"]) if len(sel) else []):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (m, lab) in zip(axs, [("itl", "median ITL (ms)"), ("ttft", "median TTFT (ms)")]):
        xs = []; labels = []
        for k, ds in enumerate(["sharegpt", "variable"]):
            for b, be in enumerate(["triton", "flashinfer"]):
                x0 = k * 5 + b * 2
                r = s[(s["dataset"] == ds) & (s["backend"] == be)]
                pv = PAPER[(ds, be)][m]
                ax.bar(x0, pv, color=COL[be], alpha=.35, hatch="//", edgecolor=COL[be])
                ax.text(x0, pv, f"{pv:.1f}", ha="center", va="bottom", fontsize=8)
                if len(r):
                    v = r.iloc[0][f"median_{m}_ms"]; e = r.iloc[0][f"median_{m}_std"]
                    ax.bar(x0 + 0.9, v, color=COL[be], yerr=0 if pd.isna(e) else e, capsize=3)
                    ax.text(x0 + 0.9, v, f"{v:.1f}\n@{r.iloc[0]['max_rate_under_slo']:g}r/s", ha="center", va="bottom", fontsize=7)
                xs += [x0, x0 + 0.9]; labels += [f"paper\n{be}", f"ours\n{be}"]
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel(lab)
        ax.set_title(f"{lab}: ShareGPT (left) | Variable (right)", fontsize=9)
    fig.suptitle(f"Fig. 7, Llama 3.1 8B: paper (H100 SXM, hatched) vs ours (H100 64GB, solid) [{cfg}, {var}]\n"
                 f"ours = highest tested rate with mean P99 TTFT < 200 ms", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig7_{cfg}_{var}.png", dpi=130); plt.close(fig)
print("figures in", FIG)

# ---- decode-step time vs batch size, from the server logs ("Decode batch" lines, logged every 40 decode steps;
# gen throughput is averaged over that interval, so step_ms = running_req / throughput includes interleaved prefills)
dec = []
pat = re.compile(r"Decode batch\. #running-req: (\d+), #token: (\d+), token usage: [\d.]+, gen throughput \(token/s\): ([\d.]+)")
for f in glob.glob(f"{RAW}/*__*__*__*/server_*.log"):
    tag = os.path.basename(os.path.dirname(f)); parts = tag.split("__")
    if tag.startswith("debug"): continue
    for line in open(f, errors="ignore"):
        m = pat.search(line)
        if m and float(m[3]) > 0:
            b, t, thr = int(m[1]), int(m[2]), float(m[3])
            dec.append(dict(cfg=parts[0], backend=parts[1], dataset=parts[2], variant=parts[3], bs=b, kv_tokens=t, step_ms=1e3 * b / thr))
dec = pd.DataFrame(dec)
if len(dec):
    bins = [0, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 4096]
    dec["bs_bin"] = pd.cut(dec["bs"], bins)
    t = dec.groupby(["cfg", "variant", "dataset", "backend", "bs_bin"], observed=True).agg(
        n=("step_ms", "size"), bs=("bs", "median"), kv_tokens=("kv_tokens", "median"), step_ms=("step_ms", "median")).reset_index()
    t.to_csv(f"{OUT}/exp2_decode_step_vs_batch.csv", index=False)
    for (cfg, var), gg in t.groupby(["cfg", "variant"]):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for i, ds in enumerate(["sharegpt", "variable"]):
            for be, g in gg[gg["dataset"] == ds].groupby("backend"):
                g = g[g["n"] >= 3]
                axs[i].plot(g["bs"], g["step_ms"], "o-", color=COL.get(be, "k"), label=be)
            axs[i].set_xscale("log", base=2); axs[i].set_xlabel("running requests (decode batch size)")
            axs[i].set_ylabel("ms per decode step (from log throughput)"); axs[i].set_title(ds); axs[i].grid(alpha=.3); axs[i].legend()
        fig.suptitle(f"Decode step time vs batch ({cfg}, {var})"); fig.tight_layout()
        fig.savefig(f"{FIG}/decode_step_vs_batch_{cfg}_{var}.png", dpi=130); plt.close(fig)
print("done")

# ---- server crash bookkeeping (CUDA illegal memory access seen with FlashInfer 0.2 + radix cache)
cr = []
for f in glob.glob(f"{OUT}/raw*/*/server_*.log"):
    tag = os.path.basename(os.path.dirname(f)); txt = open(f, errors="ignore").read()
    cr.append(dict(tag=tag, log=os.path.basename(f), illegal_memory_access="illegal memory access" in txt,
                   prefill_batches=txt.count("Prefill batch."), decode_log_lines=txt.count("Decode batch.")))
cr = pd.DataFrame(cr).sort_values(["tag", "log"]); cr.to_csv(f"{OUT}/exp2_server_crashes.csv", index=False)
print(cr.groupby("tag").agg(servers=("log", "size"), crashes=("illegal_memory_access", "sum"), prefills=("prefill_batches", "sum")).to_string())

# ---- static-batch decode-step benchmark (exp2/bench/bench_decode_step.py)
ds = []
for f in glob.glob(f"{OUT}/decode_step/*.txt"):
    for line in open(f):
        if line.startswith("RESULT "): ds.append(json.loads(line[7:]))
ds = pd.DataFrame(ds)
if len(ds):
    ds.to_csv(f"{OUT}/exp2_decode_step_static.csv", index=False)
    fi016 = ds[(ds["venv"] == "sglang_fi016") & (ds["backend"] == "flashinfer")]
    ds = ds[ds["venv"] == "sglang"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, il in zip(axs, sorted(ds["input_len"].unique())):
        for (be, ctx, cg), g in ds[ds["input_len"] == il].groupby(["backend", "context_length", "cuda_graph"]):
            g = g.sort_values("batch_size")
            ax.plot(g["batch_size"], g["decode_step_ms"], ("-" if cg else ":") + ("o" if ctx > 4096 else "s"),
                    color=COL[be], alpha=1 if ctx > 4096 else .55,
                    label=f"{be}, ctx {ctx//1024}K, {'CUDA graph' if cg else 'eager'}")
        ax.set_xlabel("decode batch size (static)"); ax.set_ylabel("ms per decode step (all 32 layers + sampling)")
        ax.set_title(f"input length {il} tokens"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    fig.suptitle("SGLang 0.3.4 decode step, Llama-3.1-8B fp16, H100 64GB (FlashInfer 0.2.0.post1 vs Triton backend)")
    fig.tight_layout(); fig.savefig(f"{FIG}/decode_step_static.png", dpi=130); plt.close(fig)
    piv = ds[ds["input_len"] == 1024].pivot_table(index=["backend", "context_length", "cuda_graph"], columns="batch_size", values="decode_step_ms")
    print(piv.round(2).to_string())
    if len(fi016):
        both = pd.concat([ds[ds["backend"] == "flashinfer"].assign(fi="0.2.0.post1"), fi016.assign(fi="0.1.6")])
        piv2 = both[(both["input_len"] == 1024) & (both["context_length"] > 4096)].pivot_table(
            index=["fi", "cuda_graph"], columns="batch_size", values="decode_step_ms")
        piv2.round(2).to_csv(f"{OUT}/exp2_decode_step_fi016_vs_fi02.csv"); print(piv2.round(2).to_string())
