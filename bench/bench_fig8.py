"""
Experiment 1 prototype -- FlashInfer vs FlashAttention-2 batch decode (paper Sec. 4.2 / Fig. 8).

MHA decode, batch size 16, constant (1024) and uniform (512..1024) KV lengths.
Timing with CUDA events, bandwidth utilization against the H100 SXM datasheet.
"""
import argparse
import math

import numpy as np
import torch

import flashinfer
from flash_attn import flash_attn_with_kvcache as fa2_kvcache

DEV = "cuda"
DT = torch.float16
HEAD_DIM = 128
NUM_QO_HEADS = 32
NUM_KV_HEADS = 32
PEAK_BW = 3.35e12  # H100 SXM datasheet


def gen_lengths(dist, bs, seed, mean_len=1024):
    rng = np.random.default_rng(seed)
    if dist == "constant":
        return [mean_len] * bs
    if dist == "uniform":
        return [int(x) for x in rng.integers(mean_len // 2, mean_len + 1, bs)]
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


def build_decode(lens, page_size=16):
    bs = len(lens)
    Hq, Hk, D = NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM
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
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    w.plan(indptr, indices, last, Hq, Hk, D, page_size, q_data_type=DT, kv_data_type=DT)

    q4 = q.unsqueeze(1)
    kernels = {
        "FlashInfer": lambda: w.run(q, kv_data),
        "FA2": lambda: fa2_kvcache(q4, k_c, v_c, cache_seqlens=seqlens),
    }
    bytes_moved = sum(lens) * 2 * Hk * D * 2
    return kernels, bytes_moved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dists", default="constant,uniform")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    for dist in a.dists.split(","):
        for seed in range(a.seeds if dist != "constant" else 1):
            lens = gen_lengths(dist, a.batch_size, seed)
            kernels, nbytes = build_decode(lens)
            for name, fn in kernels.items():
                t = time_ms(fn)
                print(f"{dist:8s} s{seed} {name:10s} {t*1e3:8.1f}us  bw={nbytes / (t / 1e3) / PEAK_BW * 100:5.1f}%")


if __name__ == "__main__":
    main()
