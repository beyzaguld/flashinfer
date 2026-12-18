"""
Diagnostic: per-kernel time breakdown of the cascade variants for a few configurations, to explain
*why* FlashInfer's stock MultiLevelCascadeAttentionWrapper is slower or faster than our fused plan.
Also runs the MultiLevel wrapper with the FA2 prefill template forced (backend ablation).
Output: results/agent/diag_breakdown.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import bench_fig8 as B  # noqa
import variants as V  # noqa
import workload as W  # noqa


def per_kernel(fn, iters=20):
    for _ in range(3):
        B.flush_l2(); fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            B.flush_l2(); fn()
        torch.cuda.synchronize()
    agg = {}
    for ev in prof.events():
        if ev.device_type != torch.autograd.DeviceType.CUDA:
            continue
        nm = ev.name
        if "FillFunctor<int>" in nm or nm.startswith("Memcpy") or nm.startswith("Memset"):
            continue
        short = nm.split("<")[0].replace("void ", "").replace("flashinfer::", "")[:60]
        agg[short] = agg.get(short, 0.0) + ev.time_range.elapsed_us() / iters
    return agg


def build_ml_backend(pool, q, backend, n_levels=None):
    levels = V.level_partition(pool, n_levels)
    wl = pool.wl
    qo_cum = np.concatenate([[0], np.cumsum(wl.qo_len)]).astype(np.int32)
    ws = torch.empty(V.WS_BYTES, dtype=torch.uint8, device=V.DEV)
    import flashinfer
    w = flashinfer.MultiLevelCascadeAttentionWrapper(len(levels), ws, "NHD")
    for pw in w._batch_prefill_wrappers:
        pw._backend = backend
    arrs = []
    for segs in levels:
        qo = np.array([qo_cum[s[0]] for s in segs] + [qo_cum[-1]], np.int32)
        kvp = np.concatenate([[0], np.cumsum([len(s[2]) for s in segs])]).astype(np.int32)
        idx = np.concatenate([s[2] for s in segs]).astype(np.int32)
        last = np.array([s[3] for s in segs], np.int32)
        arrs.append((qo, kvp, idx, last))
    w.plan([V._t(a[0]) for a in arrs], [V._t(a[1]) for a in arrs], [V._t(a[2]) for a in arrs],
           [V._t(a[3]) for a in arrs], V.HQ, pool.hk, V.D, V.PAGE, q_data_type=V.DT)
    return V.Variant(f"FI-ML-{len(levels)}-{backend}", lambda: w.run(q, pool.data))


def main():
    V.probe_lse_base()
    cfgs = [
        dict(T=4096, r=0.9, bs=256, depth=1, b=256, dist="constant"),
        dict(T=4096, r=0.5, bs=256, depth=1, b=256, dist="constant"),
        dict(T=4096, r=0.99, bs=64, depth=1, b=64, dist="constant"),
        dict(T=4096, r=0.9, bs=16, depth=1, b=16, dist="skewed"),
        dict(T=4096, r=0.9, bs=64, depth=3, b=4, dist="skewed"),
        dict(T=16384, r=0.95, bs=64, depth=1, b=64, dist="skewed"),
    ]
    rows = []
    for c in cfgs:
        wl = W.ratio_tree(c["T"], c["r"], c["bs"], c["depth"], c["b"], c["dist"])
        pool = V.KVPool(wl, 8)
        q = torch.randn(wl.bs, V.HQ, V.D, dtype=V.DT, device=V.DEV)
        ref = V.reference(pool, q, np.arange(wl.bs + 1), [0, wl.bs - 1])
        allm = [n.id for n in wl.nodes]
        vs = [V.build_flat(pool, q, "cc"), V.build_flat(pool, q, "tc"),
              V.build_multilevel(pool, q), build_ml_backend(pool, q, "fa2"), build_ml_backend(pool, q, "fa3"),
              V.build_fused(pool, q, allm, "fa2", "cc", name="OURS-fa2-cc"),
              V.build_fused(pool, q, allm, "fa3", "tc", name="OURS-fa3-tc")]
        for v in vs:
            o = v.run().float()
            err = max((o[r] - ref[r][0]).abs().max().item() for r in ref)
            agg = per_kernel(v.run)
            tot = sum(agg.values())
            print(c, v.name, f"total={tot:.1f}us err={err:.1e}", flush=True)
            for k, t in sorted(agg.items(), key=lambda x: -x[1]):
                print(f"     {t:9.1f}  {k}")
                rows.append(dict(c, variant=v.name, kernel=k, us=t, total_us=tot, err=err))
        del pool, vs
        torch.cuda.empty_cache()
    os.makedirs(os.path.join(HERE, "..", "results", "agent"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "..", "results", "agent", "diag_breakdown.csv"), index=False)


if __name__ == "__main__":
    main()
