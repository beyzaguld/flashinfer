"""
Agent-workload benchmark: shared-prefix (tree) batches, all attention variants of variants.py.

For every configuration: build the workload (workload.py), the paged KV pool, all variants;
verify every variant against an fp32 reference; then measure
  kernel_us : GPU kernel time per call (torch.profiler, sum of all kernels, L2 flushed before
              each call; same method as Exp1 / bench_fig8.py)
  graph_us  : per-call time when the call is replayed from a CUDA graph (L2 flushed in the graph,
              flush time subtracted). Includes the gaps/tails between dependent kernels.
  eager_us  : per-call wall time of back-to-back eager calls (host launch overhead bound)
  plan_us   : host time of plan() (index H2D copies + FlashInfer scheduler), once per decode step

Usage: python bench_agent.py --grid A --shard 0 --nshards 4 --out results/agent/gridA_0.csv
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import bench_fig8 as B  # noqa: E402  (flush_l2, kernel_time_ms)
import variants as V  # noqa: E402
import workload as W  # noqa: E402

HEADS = {  # name -> (num_qo_heads, num_kv_heads)
    "GQA4": (32, 8),      # Llama-3.1-8B
    "MHA": (32, 32),
    "GQA8": (16, 2),      # Llama-3.1-70B, TP=4 (per-GPU heads), as in the paper's 70B run
}


# ----------------------------------------------------------------------------- timing helpers
_FLUSH_G = {}


def _capture(fn, K):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(K):
            B.flush_l2()
            fn()
    return g


def _replay_us(g, reps):
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(reps):
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en) * 1e3)
    return float(np.median(ts))


def graph_time_us(fn, K=10, reps=7):
    if K not in _FLUSH_G:
        _FLUSH_G[K] = _capture(lambda: None, K)
    t0 = _replay_us(_FLUSH_G[K], reps)
    g = _capture(fn, K)
    t = _replay_us(g, reps)
    del g
    return (t - t0) / K


def eager_time_us(fn, N=20, reps=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(reps):
        st.record()
        for _ in range(N):
            fn()
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en) * 1e3 / N)
    return float(np.median(ts))


def plan_time_us(plan, reps=7):
    if plan is None:
        return float("nan")
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        plan()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(ts))


# ----------------------------------------------------------------------------- grids
def grid_configs(name):
    """List of config dicts. Each has 'make' args for the workload generator + heads."""
    cfgs = []
    if name == "A":   # shared ratio x batch size (depth 1: one prefix shared by the whole batch)
        for T in (1024, 4096, 16384):
            bss = (4, 8, 16, 32, 64, 128, 256) if T == 4096 else (4, 16, 64, 256)
            for heads in ("GQA4", "MHA"):
                for dist in ("constant", "skewed"):
                    for r in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99):
                        for bs in bss:
                            cfgs.append(dict(grid="A", gen="ratio", T=T, r=r, bs=bs, depth=1, b=bs,
                                             dist=dist, heads=heads, seed=0))
    elif name == "B":  # depth x branching at fixed batch size
        for bs in (64, 256):
            for heads in (("GQA4", "MHA") if bs == 64 else ("GQA4",)):
                for r in (0.5, 0.9):
                    for dist in ("constant", "skewed"):
                        for depth in (1, 2, 3, 4):
                            for b in ((bs,) if depth == 1 else (2, 4, 8, 16)):
                                if depth > 1 and b ** (depth - 1) > bs:
                                    continue
                                cfgs.append(dict(grid="B", gen="ratio", T=4096, r=r, bs=bs, depth=depth,
                                                 b=b, dist=dist, heads=heads, seed=0))
    elif name == "C":  # the paper's parallel generation: G prompts x n samples (forest)
        for heads in ("GQA4", "GQA8"):
            for bs in (16, 64):
                for P in (256, 1024, 4096):
                    for n in (1, 2, 4, 8, 16, 32, 64):
                        if n > bs:
                            continue
                        cfgs.append(dict(grid="C", gen="pargen", P=P, n=n, bs=bs, G=bs // n, dist="skewed",
                                         suffix_mean=256, heads=heads, seed=0))
    elif name in ("T", "Ttrain", "Ttest"):  # random agent traces
        seeds = {"T": range(0, 300), "Ttrain": range(0, 100), "Ttest": range(100, 300)}[name]
        for s in seeds:
            cfgs.append(dict(grid="T", gen="trace", seed=s, heads="GQA4"))
    elif name == "TMHA":
        for s in range(300, 360):
            cfgs.append(dict(grid="T", gen="trace", seed=s, heads="MHA"))
    elif name == "P":  # append / prefill with shared prefix (new turn of qo tokens per request)
        for qo in (16, 128):
            for r in (0.5, 0.9, 0.99):
                for bs in (4, 16, 64):
                    for dist in ("constant", "skewed"):
                        cfgs.append(dict(grid="P", gen="ratio", T=4096, r=r, bs=bs, depth=1, b=bs, dist=dist,
                                         heads="GQA4", seed=0, qo=qo))
        for qo in (16, 128):
            for depth, b in ((2, 4), (3, 4)):
                cfgs.append(dict(grid="P", gen="ratio", T=4096, r=0.9, bs=64, depth=depth, b=b, dist="skewed",
                                 heads="GQA4", seed=0, qo=qo))
    elif name == "SEL":   # held-out traces, selector confirmation (GQA-4 seeds 100-299, MHA seeds 300-359)
        for s in range(100, 300):
            cfgs.append(dict(grid="SEL", gen="trace", seed=s, heads="GQA4", sel=1))
        for s in range(300, 360):
            cfgs.append(dict(grid="SEL", gen="trace", seed=s, heads="MHA", sel=1))
    elif name == "smoke":
        cfgs = [dict(grid="smoke", gen="ratio", T=2048, r=0.75, bs=8, depth=1, b=8, dist="skewed", heads="GQA4", seed=0),
                dict(grid="smoke", gen="ratio", T=2048, r=0.9, bs=16, depth=3, b=2, dist="skewed", heads="GQA4", seed=0),
                dict(grid="smoke", gen="trace", seed=3, heads="GQA4"),
                dict(grid="smoke", gen="ratio", T=2048, r=0.9, bs=8, depth=2, b=2, dist="skewed", heads="GQA4",
                     seed=0, qo=16)]
    else:
        raise ValueError(name)
    return cfgs


def make_workload(c):
    qo = c.get("qo", 1)
    if c["gen"] == "ratio":
        return W.ratio_tree(c["T"], c["r"], c["bs"], depth=c["depth"], branching=c["b"],
                            suffix_dist=c["dist"], qo_len=qo, seed=c["seed"])
    if c["gen"] == "pargen":
        return W.regular_tree([0, c["P"]], [c["G"], c["n"]], c["suffix_mean"], c["dist"], qo, c["seed"])
    if c["gen"] == "trace":
        return W.agent_trace(c["seed"], qo_len=qo)
    raise ValueError(c["gen"])


# ----------------------------------------------------------------------------- candidate plans
TAUS = (0, 2048, 8192, 32768, 131072)


def node_threshold_set(wl, tau):
    """Materialize node v iff its redundant reads (n_v - 1) * L_v >= tau tokens (and n_v >= 2)."""
    return [n.id for n in wl.nodes if (n.hi - n.lo) >= 2 and (n.hi - n.lo - 1) * n.length >= tau]


def build_sel(pool, q, c, args, depth):
    """Confirmation run of the cost-model selector: baselines + the plan chosen online by each model."""
    import costmodel as CM
    wl = pool.wl
    hq, hk = HEADS[c["heads"]]
    yield lambda: V.build_fa(pool, q, args.max_bytes)
    for k in ("cc", "tc"):
        yield (lambda k=k: V.build_flat(pool, q, k))
    if depth > 0:
        for be in (None, "fa2"):
            yield (lambda be=be: V.build_multilevel(pool, q, None, be))
            if depth > 1:
                yield (lambda be=be: V.build_multilevel(pool, q, 2, be))
        all_nodes = [n.id for n in wl.nodes]
        for rk in ("cc", "tc"):
            yield (lambda rk=rk: V.build_fused(pool, q, all_nodes, "fa2", rk, name=f"OURS-all-fa2-{rk}"))
    for mname in args.models.split(","):
        model = CM.CostModel.from_json(open(os.path.join(args.model_dir, f"{mname}.json")).read())
        t0 = time.perf_counter()
        M, kind, pred = CM.select(model, wl, hq, hk)
        sel_us = (time.perf_counter() - t0) * 1e6

        def mk(M=M, kind=kind, pred=pred, sel_us=sel_us, mname=mname):
            v = V.build_fused(pool, q, M, "fa2", kind, name=f"SEL-{mname}")
            v.info.update(sel_us=sel_us, sel_nM=len(M), sel_kind=kind, sel_pred_us=pred,
                          sel_M=" ".join(map(str, M)))
            return v
        yield mk


def build_all(pool, q, c, args):
    """Yield variants lazily (so big buffers can be freed between them)."""
    wl = pool.wl
    decode = bool((wl.qo_len == 1).all())
    depth = max([n.depth for n in wl.nodes], default=-1) + 1
    if c.get("sel"):
        yield from build_sel(pool, q, c, args, depth)
        return
    # baselines
    yield lambda: V.build_fa(pool, q, args.max_bytes)
    kinds = ("cc", "tc") if decode else ("fa2", "fa3")
    for k in kinds:
        yield (lambda k=k: V.build_flat(pool, q, k))
    if decode and args.flatdup:
        yield lambda: V.build_flat_dup(pool, q, "cc", args.max_bytes)
    if depth == 0:
        return
    for be in (None, "fa2"):                                     # stock wrapper (auto) / FA2 forced
        yield (lambda be=be: V.build_multilevel(pool, q, None, be))     # FI-ML-(depth+1)
        if depth > 1:
            yield (lambda be=be: V.build_multilevel(pool, q, 2, be))    # FI-ML-2 (only roots shared)
    all_nodes = [n.id for n in wl.nodes]
    # OURS fused with all nodes: all backend combos
    for pb in ("fa2", "fa3"):
        for rk in kinds:
            yield (lambda pb=pb, rk=rk: V.build_fused(pool, q, all_nodes, pb, rk,
                                                       name=f"OURS-all-{pb}-{rk}"))
    # level subsets (only for regular trees with depth >= 2) and node thresholds
    yield "PICK_COMBO"
    if depth >= 2 and c["gen"] != "trace":
        for k in range(1, depth):
            for S in itertools.combinations(range(depth), k):
                M = [n.id for n in wl.nodes if n.depth in S]
                yield ("lev", "OURS-lev" + "".join(map(str, S)), M)
    seen = {tuple(sorted(all_nodes))}
    for tau in TAUS:
        M = node_threshold_set(wl, tau)
        key = tuple(sorted(M))
        if key in seen or not M:
            continue
        seen.add(key)
        yield ("tau", f"OURS-tau{tau}", M)


def run_config(c, args, rows, out):
    hq, hk = HEADS[c["heads"]]
    V.HQ = hq
    wl = make_workload(c)
    st = wl.stats()
    kv_tokens_distinct = st["total_tok_distinct"]
    if kv_tokens_distinct * 2 * hk * V.D * 2 > args.max_pool_bytes:
        print(f"[skip] pool too large: {c}", flush=True)
        return
    pool = V.KVPool(wl, hk, seed=c.get("seed", 0))
    qo_total = int(wl.qo_len.sum())
    torch.manual_seed(1234)
    q = torch.randn(qo_total, hq, V.D, dtype=V.DT, device=V.DEV)
    qo_indptr = np.concatenate([[0], np.cumsum(wl.qo_len)])
    rng = np.random.default_rng(0)
    if wl.bs <= args.verify_all_bs:
        vreq = list(range(wl.bs))
    else:
        vreq = sorted(set([0, wl.bs - 1] + list(rng.choice(wl.bs, args.verify_n, replace=False))))
    ref = V.reference(pool, q, qo_indptr, vreq)
    base = dict(c)
    base.update({f"w_{k}": v for k, v in st.items()})
    base["meta"] = json.dumps({k: v for k, v in wl.meta.items()}, default=str)
    base["hq"], base["hk"] = hq, hk
    base["bytes_logical"] = pool.bytes_logical()
    base["bytes_distinct"] = pool.bytes_distinct()
    best_combo = None
    results = {}
    for item in build_all(pool, q, c, args):
        if item == "PICK_COMBO":
            cands = {k: v for k, v in results.items() if k.startswith("OURS-all-")}
            if cands:
                best_combo = min(cands, key=lambda k: cands[k]).split("-")[2:4]
            continue
        try:
            if isinstance(item, tuple):
                if best_combo is None:
                    continue
                _, nm, M = item
                vs = [V.build_fused(pool, q, M, best_combo[0], best_combo[1], name=nm)]
            else:
                vs = item()
                if vs is None:
                    continue
                if not isinstance(vs, list):
                    vs = [vs]
        except Exception as e:  # noqa
            print(f"[err-build] {c} : {e}", flush=True)
            traceback.print_exc()
            continue
        for v in vs:
            try:
                o = v.run()
                torch.cuda.synchronize()
                o = o.reshape(qo_total, hq, V.D).float()
                err = max((o[qo_indptr[r]:qo_indptr[r + 1]] - ref[r]).abs().max().item() for r in vreq)
                kt, names = B.kernel_time_ms(v.run, iters=args.iters, warmup=3)
                kt *= 1e3
                gt = graph_time_us(v.run) if args.graph else float("nan")
                et = eager_time_us(v.run) if args.eager else float("nan")
                pt = plan_time_us(v.plan)
            except Exception as e:  # noqa
                print(f"[err-run] {v.name} {c}: {e}", flush=True)
                traceback.print_exc()
                continue
            ok = err < args.tol
            results[v.name] = kt if ok else float("inf")
            row = dict(base, variant=v.name, kernel_us=kt, graph_us=gt, eager_us=et, plan_us=pt,
                       max_abs_err=err, ok=ok, n_kernels=sum(names.values()) / args.iters,
                       kernels=";".join(sorted(names)), combo="-".join(best_combo) if best_combo else "",
                       **{f"i_{k}": val for k, val in v.info.items()})
            rows.append(row)
            print(f"{c.get('grid')} {json.dumps({k: c[k] for k in c if k not in ('grid', 'gen')})} "
                  f"{v.name:22s} k={kt:8.1f}us g={gt:8.1f} e={et:8.1f} plan={pt:7.1f} err={err:.1e}"
                  f"{'' if ok else '  !!FAIL'}", flush=True)
            del v
        del vs
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out, index=False)
    del pool, q, ref
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="smoke")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--graph", type=int, default=1)
    ap.add_argument("--eager", type=int, default=1)
    ap.add_argument("--flatdup", type=int, default=1)
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--verify-all-bs", type=int, default=32)
    ap.add_argument("--verify-n", type=int, default=24)
    ap.add_argument("--max-bytes", type=float, default=14e9)
    ap.add_argument("--max-pool-bytes", type=float, default=24e9)
    ap.add_argument("--models", default="costmodel,costmodel_grids")
    ap.add_argument("--model-dir", default=os.path.join(HERE, "..", "results", "agent"))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out or f"results/agent/grid{args.grid}_{args.shard}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print("lse probe:", V.probe_lse_base(), flush=True)
    print(torch.cuda.get_device_name(0), "flashinfer", __import__("flashinfer").__version__, flush=True)
    cfgs = grid_configs(args.grid)
    # interleave shards so each gets a mix of cheap and expensive configs
    cfgs = cfgs[args.shard::args.nshards]
    print(f"{len(cfgs)} configs in shard {args.shard}/{args.nshards}", flush=True)
    rows = []
    t0 = time.time()
    for i, c in enumerate(cfgs):
        try:
            run_config(c, args, rows, out)
        except torch.cuda.OutOfMemoryError as e:
            print(f"[oom] {c}: {e}", flush=True)
            torch.cuda.empty_cache()
        except Exception as e:  # noqa
            print(f"[err-config] {c}: {e}", flush=True)
            traceback.print_exc()
        print(f"--- config {i + 1}/{len(cfgs)} done, {time.time() - t0:.0f}s elapsed", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
