"""
Experiment 1 add-on: end-to-end (host + device) latency of one attention call when launched
eagerly vs. replayed from a CUDA graph (how SGLang/vLLM run decode). Shows how much of the
eager wall-clock time is Python/launch overhead that CUDA graphs remove.

For each kernel we capture a graph of N back-to-back calls (no L2 flush inside, so the time is
a warm-L2 number for the small GQA caches), and compare with N eager calls in the same setting.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_fig8 as B  # noqa: E402

N = 20


def eager_us(fn, reps=20):
    for _ in range(5):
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


def graph_us(fn, reps=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(N):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(reps):
        st.record()
        g.replay()
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en) * 1e3 / N)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cudagraph.csv")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    rows = []
    for dist in ["constant", "uniform", "skewed"]:
        for seed in (range(a.seeds) if dist != "constant" else [0]):
            lens = B.gen_lengths(dist, 16, seed)
            for hname, hk in B.HEAD_CONFIGS.items():
                kernels, nbytes, _ = B.build_decode(lens, hk, 16)
                for k, fn in kernels.items():
                    try:
                        e = eager_us(fn)
                        g = graph_us(fn)
                    except Exception as ex:  # noqa
                        print(f"[err] {k} {hname} {dist}: {ex}")
                        continue
                    rows.append(dict(mode="decode", heads=hname, dist=dist, seed=seed, kernel=k,
                                     eager_us=e, graph_us=g))
                    print(f"decode {dist:8s} s{seed} {hname:6s} {k:14s} eager={e:7.1f}us graph={g:7.1f}us", flush=True)
                del kernels
                torch.cuda.empty_cache()
            kernels, flops, _ = B.build_prefill(lens, 32, 16)
            for k, fn in kernels.items():
                try:
                    e = eager_us(fn)
                    g = graph_us(fn)
                except Exception as ex:  # noqa
                    print(f"[err] prefill {k} {dist}: {ex}")
                    continue
                rows.append(dict(mode="prefill", heads="MHA", dist=dist, seed=seed, kernel=k,
                                 eager_us=e, graph_us=g))
                print(f"prefill {dist:8s} s{seed} MHA    {k:20s} eager={e:7.1f}us graph={g:7.1f}us", flush=True)
            del kernels
            torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(a.out, index=False)
    print("DONE", a.out)


if __name__ == "__main__":
    main()
