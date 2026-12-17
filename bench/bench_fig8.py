"""
Experiment 1 prototype -- FlashInfer vs FlashAttention-2 batch decode (paper Sec. 4.2 / Fig. 8).

MHA / GQA-4 / GQA-8 decode, batch size 16, constant (1024), uniform (512..1024) and
skewed (Zipf, mean 1024) KV lengths. FlashInfer vs FA2 and FA3 (hopper/, commit c1d146c).
Timing with CUDA events, bandwidth utilization against the H100 SXM datasheet.
"""
import argparse
import math

import numpy as np
import torch

import flashinfer
from flash_attn import flash_attn_with_kvcache as fa2_kvcache

try:
    import flash_attn_interface as fa3  # FlashAttention-3 (hopper/)
    HAS_FA3 = True
except Exception as e:  # noqa
    print("[warn] FA3 not available:", e)
    HAS_FA3 = False

DEV = "cuda"
DT = torch.float16
HEAD_DIM = 128
NUM_QO_HEADS = 32
HEAD_CONFIGS = {"MHA": 32, "GQA-4": 8, "GQA-8": 4}
PEAK_BW = 3.35e12  # H100 SXM datasheet


def gen_lengths(dist, bs, seed, mean_len=1024, zipf_a=1.2):
    rng = np.random.default_rng(seed)
    if dist == "constant":
        return [mean_len] * bs
    if dist == "uniform":
        return [int(x) for x in rng.integers(mean_len // 2, mean_len + 1, bs)]
    if dist == "skewed":
        # Zipf-like: power law on [mean/64, 16*mean], rescaled to the target mean
        raw = rng.zipf(zipf_a + 1.0, bs).astype(np.float64)
        raw = np.clip(raw, 1, 1024)
        return [int(x) for x in np.clip(np.round(raw / raw.mean() * mean_len), 1, None)]
    raise ValueError(dist)


def time_ms(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


def build_decode(lens, num_kv_heads, page_size=16):
    bs = len(lens)
    Hq, Hk, D = NUM_QO_HEADS, num_kv_heads, HEAD_DIM
    q = torch.randn(bs, Hq, D, dtype=DT, device=DEV)
    maxL = max(lens)
    k_c = torch.zeros(bs, maxL, Hk, D, dtype=DT, device=DEV)
    v_c = torch.zeros(bs, maxL, Hk, D, dtype=DT, device=DEV)
    for b, L in enumerate(lens):
        k_c[b, :L] = torch.randn(L, Hk, D, dtype=DT, device=DEV)
        v_c[b, :L] = torch.randn(L, Hk, D, dtype=DT, device=DEV)
    seqlens = torch.tensor(lens, dtype=torch.int32, device=DEV)

    # FlashInfer paged KV (NHD), same data copied into pages
    pages_per = [math.ceil(L / page_size) for L in lens]
    kv_data = torch.zeros(sum(pages_per), 2, page_size, Hk, D, dtype=DT, device=DEV)
    p = 0
    for b, L in enumerate(lens):
        for j in range(pages_per[b]):
            s, e = j * page_size, min(L, (j + 1) * page_size)
            kv_data[p, 0, : e - s] = k_c[b, s:e]
            kv_data[p, 1, : e - s] = v_c[b, s:e]
            p += 1
    indptr = torch.tensor([0] + list(np.cumsum(pages_per)), dtype=torch.int32, device=DEV)
    indices = torch.arange(sum(pages_per), dtype=torch.int32, device=DEV)
    last = torch.tensor([L - (pp - 1) * page_size for L, pp in zip(lens, pages_per)],
                        dtype=torch.int32, device=DEV)
    kernels = {}
    for tc in (False, True):
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=tc)
        w.plan(indptr, indices, last, Hq, Hk, D, page_size, q_data_type=DT, kv_data_type=DT)
        kernels[f"FlashInfer{'-TC' if tc else ''}"] = (lambda w=w: w.run(q, kv_data))

    q4 = q.unsqueeze(1)
    kernels["FA2"] = lambda: fa2_kvcache(q4, k_c, v_c, cache_seqlens=seqlens)
    if HAS_FA3:
        kernels["FA3"] = lambda: fa3.flash_attn_with_kvcache(q4, k_c, v_c, cache_seqlens=seqlens)
    bytes_moved = sum(lens) * 2 * Hk * D * 2
    return kernels, bytes_moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dists", default="constant,uniform,skewed")
    ap.add_argument("--out", default="results/fig8.csv")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    rows = []
    for dist in a.dists.split(","):
        for seed in range(a.seeds if dist != "constant" else 1):
            lens = gen_lengths(dist, a.batch_size, seed)
            for hname, hk in HEAD_CONFIGS.items():
                kernels, nbytes = build_decode(lens, hk)
                for name, fn in kernels.items():
                    t = time_ms(fn)
                    bw = nbytes / (t / 1e3) / PEAK_BW
                    rows.append(dict(mode="decode", dist=dist, seed=seed, heads=hname, kernel=name,
                                     time_ms=t, bytes=nbytes, bw_util=bw))
                    print(f"{dist:8s} s{seed} {hname:6s} {name:14s} {t*1e3:8.1f}us  bw={bw * 100:5.1f}%")
                del kernels
                torch.cuda.empty_cache()
    import pandas as pd
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
