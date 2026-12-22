import argparse, csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "Nimbus Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.5, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


PANELS = (("decode", "MHA", "Decode, MHA"), ("decode", "GQA-4", "Decode, GQA-4"),
          ("decode", "GQA-8", "Decode, GQA-8"), ("prefill", "MHA", "Prefill, MHA"))


def kernels(out):
    data = {(r["mode"], r["heads"], r["dist"]): r for r in rows("results/figures/paper_comparison.csv")}
    batches = {}
    for r in rows("results/fig8_main.csv"):
        batches.setdefault((r["mode"], r["heads"], r["dist"]), {}).setdefault(r["seed"], {})[r["kernel"]] = float(r["time_ms"])
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.75), sharey=True)
    for ax, (mode, heads, title) in zip(axes, PANELS):
        for i, dist in enumerate(("constant", "uniform", "skewed")):
            r = data[mode, heads, dist]
            speedup = mean(min(v for k, v in t.items() if k.startswith("FA")) / min(v for k, v in t.items() if k.startswith("FlashInfer"))
                           for t in batches[mode, heads, dist].values())
            print(mode, heads, dist, "%.3f" % speedup)
            values = [float(r[k]) for k in ("ours_FI", "ours_FA", "paper_FI", "paper_FA")]
            for j, (v, c, a) in enumerate(zip(values, (BLUE, ORANGE, BLUE, ORANGE), (1, 1, 0.4, 0.4))):
                x = i + (j - 1.5) * 0.2 + (0.02 if j > 1 else -0.02)
                ax.bar(x, v, 0.17, color=c, alpha=a, linewidth=0)
            top = max(values) + 3
            ax.text(i, top + 8, "%.2f×" % speedup, ha="center", fontsize=6.5, fontweight="bold")
            ax.text(i, top, "paper %.2f×" % float(r["paper_ratio"]), ha="center", fontsize=5.5, color=MUTED)
        ax.set_xticks(range(3), ("constant", "uniform", "skewed"))
        ax.set_title(title)
        ax.set_ylim(0, 108)
        grid(ax)
    axes[0].set_ylabel("Utilization (%)")
    fig.legend(handles=[Patch(color=BLUE, label="FlashInfer, ours"), Patch(color=ORANGE, label="FlashAttention, ours"),
                        Patch(color=BLUE, alpha=0.4, label="FlashInfer, paper"),
                        Patch(color=ORANGE, alpha=0.4, label="FlashAttention, paper")],
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.03), columnspacing=1.6, handlelength=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.8)
    fig.savefig(out + "/exp1_utilization.pdf")


def serving(out):
    step = [r for r in rows("results/exp2/exp2_decode_step_static.csv") if r["venv"] == "sglang" and r["input_len"] == "1024"]
    series = [("triton", "131072", "True", "Triton, 128K context", ORANGE, "-", "o"),
              ("triton", "131072", "False", "Triton, no CUDA graph", ORANGE, ":", "^"),
              ("triton", "4096", "True", "Triton, 4K context", ORANGE, "--", "s"),
              ("flashinfer", "131072", "True", "FlashInfer", BLUE, "-", "o")]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.75))
    ax = axes[0]
    for backend, context, graph, label, color, style, marker in series:
        pts = sorted((int(r["batch_size"]), float(r["decode_step_ms"])) for r in step
                     if r["backend"] == backend and r["context_length"] == context and r["cuda_graph"] == graph)
        ax.plot(*zip(*pts), color=color, linestyle=style, marker=marker, markersize=3.2, linewidth=1.2, label=label)
    ax.set_xlabel("Decode batch size (1024-token inputs)")
    ax.set_ylabel("Decode step (ms)")
    ax.set_ylim(0, 80)
    ax.set_xlim(0, 164)
    ax.legend(loc="upper left", handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)

    runs = {}
    for r in rows("results/exp2/exp2_runs.csv"):
        if r["cfg"] == "sglang" and r["valid"] == "True":
            runs.setdefault((r["dataset"], r["variant"], r["backend"], float(r["rate"])), {})[r["rep"]] = float(r["median_itl_ms"])
    for ax, dataset, title, paper in ((axes[1], "sharegpt", "ShareGPT", 1.61), (axes[2], "variable", "Variable", 3.25)):
        for variant, label, style, marker in (("noradix", "128K context (default)", "-", "o"), ("ctx4096", "4K context", "--", "s")):
            pts = []
            for rate in sorted({k[3] for k in runs if k[:2] == (dataset, variant)}):
                fi, triton = (runs.get((dataset, variant, b, rate), {}) for b in ("flashinfer", "triton"))
                common = sorted(set(fi) & set(triton))
                if common:
                    pts.append((rate, sum(triton[c] for c in common) / sum(fi[c] for c in common)))
            print(dataset, variant, " ".join("%g:%.2f" % p for p in pts))
            ax.plot(*zip(*pts), color=INK if style == "-" else MUTED, linestyle=style, marker=marker, markersize=3.2, linewidth=1.2, label=label)
        ax.axhline(1, color=MUTED, linewidth=0.6)
        ax.axhline(paper, color=AQUA, linewidth=0.8, linestyle=":")
        ax.text(ax.get_xlim()[1], paper + 0.1, "paper", ha="right", va="bottom", fontsize=6, color=INK)
        ax.set_ylim(0, 6.7)
        ax.set_yticks(range(6), ["%d×" % t for t in range(6)])
        ax.set_xlabel("Request rate (req/s), %s" % title)
        ax.set_ylabel("ITL speedup over Triton")
        ax.legend(loc="upper right", handlelength=2.2, labelspacing=0.25, borderaxespad=0.1)
    for ax, name in zip(axes, "abc"):
        grid(ax)
        ax.set_title("(%s)" % name, loc="left", fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out + "/exp2_serving.pdf")


def regimes(out):
    data = rows("results/agent/summary_per_config_kernel_us.csv")
    fig, ax = plt.subplots(figsize=(3.45, 1.85))
    for heads, bytes_per_token, color, label in (("GQA4", 4096, BLUE, "GQA-4"), ("MHA", 16384, ORANGE, "MHA"), ("GQA8", 1024, AQUA, "GQA-8")):
        pts = [(float(r["w_redundant_tok"]) * bytes_per_token / 1e6, float(r["flat"]) / float(r["ours_all"])) for r in data
               if r["heads"] == heads and r["grid"] in "ABCT" and r["ours_all"] and r["flat"] and float(r["w_redundant_tok"]) > 0]
        ax.scatter(*zip(*pts), s=5, color=color, alpha=0.55, linewidths=0, label=label)
    ax.axhline(1, color=INK, linewidth=0.7)
    ax.axvspan(100, 300, color="#d9d9d9", alpha=0.6, linewidth=0, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5×", "1×", "2×", "5×", "10×"])
    ax.minorticks_off()
    ax.set_xlabel("Redundant KV reads of flat decode (MB per layer)")
    ax.set_ylabel("Cascade speedup over flat")
    grid(ax)
    ax.legend(loc="upper left", markerscale=2, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(out + "/agent_regimes.pdf")


KERNELS = (("FlashInfer", "FlashInfer, CUDA cores", BLUE), ("FlashInfer-TC", "FlashInfer, tensor cores", AQUA),
           ("FA2", "FA2", ORANGE), ("FA3", "FA3", YELLOW))


def sweep(out):
    batches = {}
    for r in rows("results/sweep_bs1_4_16_64_128.csv"):
        key = (r["mode"], r["heads"], r["dist"], int(r["mean_len_target"]), int(r["batch_size"]))
        batches.setdefault(key, {}).setdefault(r["seed"], {})[r["kernel"]] = float(r["time_ms"])
    fig, axes = plt.subplots(3, 4, figsize=(7.1, 4.3), sharex=True, sharey=True)
    sizes = (1, 4, 16, 64, 128)
    for i, dist in enumerate(("constant", "uniform", "skewed")):
        for j, (mode, heads, title) in enumerate(PANELS):
            ax = axes[i][j]
            for length, color, marker in ((256, AQUA, "^"), (1024, BLUE, "o"), (4096, ORANGE, "s")):
                points = []
                for x, size in enumerate(sizes):
                    seeds = batches.get((mode, heads, dist, length, size), {}).values()
                    if seeds:
                        ratio = mean(min(v for k, v in t.items() if k.startswith("FA")) /
                                     min(v for k, v in t.items() if k.startswith("FlashInfer")) for t in seeds)
                        points.append((x, ratio, all("FA3" in t for t in seeds)))
                ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linewidth=1.2)
                for x, y, full in points:
                    ax.plot(x, y, marker=marker, markersize=3.5, color=color, markerfacecolor=color if full else "white")
            ax.axhline(1, color=INK, linewidth=0.6)
            ax.set_xticks(range(len(sizes)), sizes)
            grid(ax)
            if i == 0:
                ax.set_title(title)
            if i == 2:
                ax.set_xlabel("Batch size")
            if j == 0:
                ax.set_ylabel("Speedup, %s lengths" % dist)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, markersize=3.5, linewidth=1.2, label="mean length %d" % n)
                        for n, c, m in ((256, AQUA, "^"), (1024, BLUE, "o"), (4096, ORANGE, "s"))] +
               [Line2D([], [], color=INK, marker="o", markersize=3.5, linestyle="none", markerfacecolor="white", label="FA3 cache too large in some batches")],
               ncol=4, loc="lower center", columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.8)
    fig.savefig(out + "/exp1_sweep.pdf")


def launch(out):
    data = {}
    for r in rows("results/cudagraph.csv"):
        data.setdefault((r["mode"], r["heads"], r["dist"], r["kernel"]), []).append((float(r["eager_us"]), float(r["graph_us"])))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.75))
    for ax, (mode, heads, title) in zip(axes, PANELS):
        for i, dist in enumerate(("constant", "uniform", "skewed")):
            for j, (kernel, _, color) in enumerate(KERNELS):
                values = data[mode, heads, dist, kernel]
                x = i + (j - 1.5) * 0.2
                ax.bar(x, mean(v[0] for v in values), 0.17, color=color, alpha=0.35, linewidth=0)
                ax.bar(x, mean(v[1] for v in values), 0.17, color=color, linewidth=0)
        ax.set_xticks(range(3), ("constant", "uniform", "skewed"))
        ax.set_title(title)
        grid(ax)
    axes[0].set_ylabel("Time per call (µs)")
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in KERNELS] +
               [Patch(color=MUTED, label="CUDA graph"), Patch(color=MUTED, alpha=0.35, label="eager")],
               ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.03), columnspacing=1.3, handlelength=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
    fig.savefig(out + "/exp1_launch.pdf")


def best_kernel(out):
    times = {}
    for part in range(4):
        for r in rows("results/adaptive/raw/decode_train_%d.csv" % part):
            if r["kernel"] in ("FI-CC-G", "FI-TC-G") and r["gpu_us"]:
                key = (r["heads"], r["dist"], int(r["mean_len_target"]), int(r["batch_size"]))
                times.setdefault(key, {}).setdefault(r["kernel"], []).append(float(r["gpu_us"]))
    lengths, sizes = (128, 256, 512, 1024, 2048, 4096, 8192), (1, 2, 4, 8, 16, 32, 64, 128, 256)
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.1), sharex=True, sharey=True)
    for i, dist in enumerate(("constant", "skewed")):
        for j, heads in enumerate(("MHA", "GQA-4", "GQA-8")):
            ax = axes[i][j]
            for y, length in enumerate(lengths):
                for x, size in enumerate(sizes):
                    t = times.get((heads, dist, length, size))
                    if not t or len(t) < 2:
                        continue
                    ratio = mean(t["FI-CC-G"]) / mean(t["FI-TC-G"])
                    gain = max(ratio, 1 / ratio)
                    ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color=ORANGE if ratio > 1 else BLUE,
                                               alpha=min(0.75, 0.12 + 1.6 * (gain - 1)), linewidth=0))
                    ax.text(x, y, "%.2f" % gain, ha="center", va="center", fontsize=5.5)
            ax.set_xlim(-0.5, len(sizes) - 0.5)
            ax.set_ylim(-0.5, len(lengths) - 0.5)
            ax.set_xticks(range(len(sizes)), sizes)
            ax.set_yticks(range(len(lengths)), lengths)
            ax.set_title("%s, %s lengths" % (heads, dist))
            if i:
                ax.set_xlabel("Batch size")
            if not j:
                ax.set_ylabel("Mean length")
    fig.legend(handles=[Patch(color=BLUE, alpha=0.6, label="CUDA-core decode faster"), Patch(color=ORANGE, alpha=0.6, label="tensor-core decode faster")],
               ncol=2, loc="lower center")
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8)
    fig.savefig(out + "/adaptive_best_kernel.pdf")


def cascade_map(out):
    data = [r for r in rows("results/agent/summary_per_config_graph_us.csv") if r["grid"] == "A" and r["T"] == "4096.0" and r["dist"] == "skewed"]
    ratios, sizes = ("0.25", "0.5", "0.75", "0.9", "0.95", "0.99"), ("4.0", "8.0", "16.0", "32.0", "64.0", "128.0", "256.0")
    variants = (("ml_stock", "stock wrapper"), ("ml_fa2", "FA2 template forced"), ("ours_all", "our fused cascade"))
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 2.9), sharex=True, sharey=True)
    for i, (heads, label) in enumerate((("GQA4", "GQA-4"), ("MHA", "MHA"))):
        cells = {(r["r"], r["bs"]): r for r in data if r["heads"] == heads}
        for j, (column, title) in enumerate(variants):
            ax = axes[i][j]
            for y, ratio in enumerate(ratios):
                for x, size in enumerate(sizes):
                    r = cells[ratio, size]
                    gain = float(r["flat"]) / float(r[column])
                    strength = abs(math.log2(gain))
                    ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color=BLUE if gain > 1 else ORANGE,
                                               alpha=min(0.75, 0.05 + 0.35 * strength), linewidth=0))
                    ax.text(x, y, "%.2f" % gain, ha="center", va="center", fontsize=6)
            ax.set_xlim(-0.5, len(sizes) - 0.5)
            ax.set_ylim(-0.5, len(ratios) - 0.5)
            ax.set_xticks(range(len(sizes)), [x[:-2] for x in sizes])
            ax.set_yticks(range(len(ratios)), ratios)
            ax.set_title("%s, %s" % (label, title))
            if i:
                ax.set_xlabel("Batch size")
            if not j:
                ax.set_ylabel("Shared ratio")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out + "/agent_cascade_map.pdf")


BUILDS = [("stock", "Stock SGLang", MUTED, "v"), ("flat", "Flat (tree off)", ORANGE, "s"),
          ("tree-decode", "Tree decode", AQUA, "^"), ("tree", "Tree + mixed steps", BLUE, "o")]


def server(out):
    data = rows("results/tree/summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.95))

    def pick(mode, **keys):
        return [r for r in data if r["mode"] == mode and all(float(r[k]) == v if k != "sweep" else r[k] == v for k, v in keys.items())]

    clients = (16, 32, 64, 128, 256, 512)
    prefixes = (0, 512, 2048, 8192, 32768)
    for mode, label, color, marker in BUILDS:
        for ax, xs, sweep, key, fixed in ((axes[0], clients, "concurrency", "concurrency", {"prefix": 8192.0}),
                                          (axes[1], prefixes, "prefix", "prefix", {"concurrency": 128.0})):
            ys = []
            for x in xs:
                r = pick(mode, sweep=sweep, **{key: float(x)}, **fixed)
                assert len(r) == 1, (mode, sweep, x, len(r))
                ys.append(r[0])
            mid = [float(r["output_tok_s"]) / 1000 for r in ys]
            ax.plot(range(len(xs)), mid, color=color, marker=marker, markersize=3.5, linewidth=1.3, label=label)
            ax.fill_between(range(len(xs)), [float(r["output_tok_s_min"]) / 1000 for r in ys],
                            [float(r["output_tok_s_max"]) / 1000 for r in ys], color=color, alpha=0.2, linewidth=0)
    axes[0].set_xticks(range(len(clients)), clients)
    axes[0].set_xlabel("Concurrent requests (8K shared prefix)")
    axes[1].set_xticks(range(len(prefixes)), ("0", "512", "2K", "8K", "32K"))
    axes[1].set_xlabel("Shared prefix, tokens (128 requests)")
    for ax in axes[:2]:
        ax.set_ylabel("Output tokens/s (thousands)")
        ax.set_ylim(0)
        grid(ax)

    cases = [("Agents, 4K", dict(sweep="agents", prefix=4096.0)), ("Agents, 4 apps × 8K", dict(sweep="agents", prefix=8192.0)),
             ("Agents, 16K", dict(sweep="agents", prefix=16384.0)), ("8 samples per prompt", dict(sweep="parallel", samples=8.0)),
             ("32 samples per prompt", dict(sweep="parallel", samples=32.0)),
             ("5-level tree, 256 req.", dict(sweep="levels", prefix=12288.0, concurrency=256.0)),
             ("Queue, 512 clients", dict(sweep="queue", prefix=8192.0, apps=16.0, concurrency=512.0))]
    ax = axes[2]
    for i, (name, keys) in enumerate(cases):
        base = pick("flat", **keys)
        assert len(base) == 1, (name, len(base))
        for mode, label, color, marker in BUILDS:
            r = pick(mode, **keys)
            if r:
                ax.plot(float(r[0]["output_tok_s"]) / float(base[0]["output_tok_s"]), i, marker=marker, color=color, markersize=4.2, linestyle="none")
    ax.axvline(1, color=ORANGE, linewidth=0.7)
    ax.set_yticks(range(len(cases)), [c[0] for c in cases])
    ax.invert_yaxis()
    ax.set_xlim(0.3, 2)
    ax.set_xlabel("Throughput relative to flat")
    grid(ax, "x")
    for ax, name in zip(axes, "abc"):
        ax.set_title("(%s)" % name, loc="left", fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=c, marker=m, markersize=3.5, linewidth=1.3, label=l) for _, l, c, m in BUILDS],
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.03), columnspacing=1.8)
    for ax, left, width in zip(axes, (0.045, 0.375, 0.79), (0.275, 0.275, 0.2)):
        ax.set_position((left, 0.27, width, 0.63))
    fig.savefig(out + "/server_throughput.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="final_report/figures")
    out = parser.parse_args().out
    os.makedirs(out, exist_ok=True)
    kernels(out)
    serving(out)
    regimes(out)
    server(out)
    sweep(out)
    launch(out)
    best_kernel(out)
    cascade_map(out)
