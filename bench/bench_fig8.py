"""
Experiment 1 -- Reproduction of FlashInfer (MLSys'25) Sec. 4.2 / Fig. 8.

Decode (MHA, GQA-4, GQA-8) bandwidth utilization and causal prefill (MHA) FLOPs
utilization of FlashInfer v0.2 vs FlashAttention (FA2 2.6.3 and FA3 from the
paper's commit c1d146c), batch size 16, three sequence-length distributions:
  constant (1024), uniform (512..1024), skewed (Zipf, mean 1024).

Timing: GPU kernel time from torch.profiler (sum of all CUDA kernels launched by
one attention call, e.g. FlashInfer split-KV decode + merge), L2 cache flushed
before every call. Wall-clock (triton do_bench, also L2-flushed) is recorded too.
FlashInfer's plan() is executed once outside the timed region (in serving it is
amortized across layers).
"""
import argparse
import ctypes
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch

import flashinfer
from flash_attn import flash_attn_with_kvcache as fa2_kvcache
from flash_attn import flash_attn_varlen_func as fa2_varlen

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
# name -> num_kv_heads   (GQA-g means group size g = qo_heads / kv_heads)
HEAD_CONFIGS = {"MHA": 32, "GQA-4": 8, "GQA-8": 4}

# H100 SXM 80GB datasheet (what the paper reports against)
H100_SXM_BW = 3.35e12
H100_SXM_FP16_DENSE = 989.4e12


# ----------------------------------------------------------------------------- GPU peaks
def gpu_peaks():
    props = torch.cuda.get_device_properties(0)
    info = {"name": props.name, "sm_count": props.multi_processor_count,
            "total_mem_GB": props.total_memory / 1e9}
    # memory clock / bus width from the CUDA runtime
    try:
        libs = glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "nvidia",
                                      "cuda_runtime", "lib", "libcudart.so*"))
        cudart = ctypes.CDLL(libs[0])
        v = ctypes.c_int()
        cudart.cudaDeviceGetAttribute(ctypes.byref(v), 36, 0)  # cudaDevAttrMemoryClockRate (kHz)
        mem_clk_khz = v.value
        cudart.cudaDeviceGetAttribute(ctypes.byref(v), 37, 0)  # cudaDevAttrGlobalMemoryBusWidth (bits)
        bus_bits = v.value
        cudart.cudaDeviceGetAttribute(ctypes.byref(v), 13, 0)  # cudaDevAttrClockRate (kHz)
        sm_clk_khz = v.value
        info.update(mem_clock_MHz=mem_clk_khz / 1e3, bus_width_bits=bus_bits,
                    sm_clock_max_MHz=sm_clk_khz / 1e3,
                    peak_bw_theoretical=mem_clk_khz * 1e3 * 2 * bus_bits / 8)
    except Exception as e:  # noqa
        print("[warn] cudart query failed", e)
        info["peak_bw_theoretical"] = H100_SXM_BW
    # Hopper: 4096 dense fp16 FLOP/clk/SM; NVIDIA's 989.4 TF spec = 132 SM @ 1830 MHz
    info["peak_fp16_dense"] = H100_SXM_FP16_DENSE * info["sm_count"] / 132
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem,power.limit",
             "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
            text=True).strip()
        info["nvidia_smi"] = out
    except Exception:
        pass
    # achievable bandwidth: large device-to-device copy (read + write)
    n = 2 * 1024 ** 3 // 2
    a = torch.empty(n, dtype=DT, device=DEV)
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(20):
        b.copy_(a)
    en.record()
    torch.cuda.synchronize()
    t = st.elapsed_time(en) / 20 / 1e3
    info["copy_bw_measured"] = 2 * a.numel() * a.element_size() / t
    # achievable fp16 matmul throughput
    m = torch.randn(8192, 8192, dtype=DT, device=DEV)
    for _ in range(3):
        m @ m
    torch.cuda.synchronize()
    st.record()
    for _ in range(20):
        m @ m
    en.record()
    torch.cuda.synchronize()
    t = st.elapsed_time(en) / 20 / 1e3
    info["matmul_flops_measured"] = 2 * 8192 ** 3 / t
    del a, b, m
    torch.cuda.empty_cache()
    return info


# ----------------------------------------------------------------------------- workloads
def gen_lengths(dist, bs, seed, mean_len=1024, zipf_a=1.2):
    rng = np.random.default_rng(seed)
    if dist == "constant":
        lens = np.full(bs, mean_len)
    elif dist == "uniform":
        # paper: uniform (512 to 1024); scaled with mean_len for the sweep
        lo, hi = mean_len // 2, mean_len
        lens = rng.integers(lo, hi + 1, bs)
    elif dist == "skewed":
        # Truncated Zipf / discrete power law  p(l) ~ l^-a  on [lmin, lmax], with the exponent a
        # solved so that E[l] = mean_len; the batch is then rescaled to the exact target mean.
        lmin, lmax = max(1, mean_len // 64), mean_len * 16
        support = np.arange(lmin, lmax + 1, dtype=np.float64)

        def mean_for(a):
            p = support ** (-a)
            return (support * p).sum() / p.sum()
        lo, hi = 0.0, 4.0  # mean_for is decreasing in a
        for _ in range(60):
            mid = (lo + hi) / 2
            if mean_for(mid) > mean_len:
                lo = mid
            else:
                hi = mid
        p = support ** (-(lo + hi) / 2)
        raw = rng.choice(support, size=bs, p=p / p.sum())
        lens = np.clip(np.round(raw / raw.mean() * mean_len), 1, None).astype(np.int64)
    else:
        raise ValueError(dist)
    return [int(x) for x in lens]


# ----------------------------------------------------------------------------- timing
_FLUSH = None


def flush_l2():
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=DEV)
    _FLUSH.zero_()


def kernel_time_ms(fn, iters=30, warmup=5):
    """Mean GPU kernel time (ms) per call, excluding the L2-flush kernel."""
    for _ in range(warmup):
        flush_l2()
        fn()
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            flush_l2()
            fn()
        torch.cuda.synchronize()
    total_us = 0.0
    names = {}
    for ev in prof.events():
        if ev.device_type != torch.autograd.DeviceType.CUDA:
            continue
        nm = ev.name
        if "FillFunctor<int>" in nm:  # the L2 flush (int32 buffer zero_())
            continue
        if nm.startswith("Memcpy") or nm.startswith("Memset"):
            continue
        total_us += ev.time_range.elapsed_us()
        names[nm[:60]] = names.get(nm[:60], 0) + 1
    return total_us / iters / 1e3, names


def wall_time_ms(fn):
    import triton.testing
    return triton.testing.do_bench(fn, warmup=25, rep=200, return_mode="median")


# ----------------------------------------------------------------------------- decode
def build_decode(lens, num_kv_heads, page_size=16, fa2_page=256, max_padded_bytes=12e9):
    bs = len(lens)
    Hq, Hk, D = NUM_QO_HEADS, num_kv_heads, HEAD_DIM
    q = torch.randn(bs, Hq, D, dtype=DT, device=DEV)
    maxL = max(lens)
    # FA's contiguous layout needs a padded [bs, maxL] cache; with skewed lengths this can be huge.
    # Above the limit we skip the contiguous FA variants (FlashInfer and FA2-paged still run).
    padded_ok = bs * maxL * Hk * D * 2 * 2 <= max_padded_bytes
    if not padded_ok:
        print(f"[info] padded cache {bs}x{maxL} too large -> skipping contiguous FA2/FA3", flush=True)
    # per-request K/V ([L, Hk, D]); the same data is laid out in every format so outputs match
    k_list = [torch.randn(L, Hk, D, dtype=DT, device=DEV) for L in lens]
    v_list = [torch.randn(L, Hk, D, dtype=DT, device=DEV) for L in lens]
    if padded_ok:
        # contiguous padded cache (FA's preferred layout): [bs, maxL, Hk, D]
        k_c = torch.zeros(bs, maxL, Hk, D, dtype=DT, device=DEV)
        v_c = torch.zeros(bs, maxL, Hk, D, dtype=DT, device=DEV)
        for b, L in enumerate(lens):
            k_c[b, :L] = k_list[b]
            v_c[b, :L] = v_list[b]
    seqlens = torch.tensor(lens, dtype=torch.int32, device=DEV)

    kernels = {}

    # ---------------- FlashInfer paged KV (NHD), page_size tokens per page
    pages_per = [math.ceil(L / page_size) for L in lens]
    n_pages = sum(pages_per)
    kv_data = torch.empty(n_pages, 2, page_size, Hk, D, dtype=DT, device=DEV)
    # copy the same K/V into pages so outputs can be compared
    p = 0
    for b, L in enumerate(lens):
        for j in range(pages_per[b]):
            s, e = j * page_size, min(L, (j + 1) * page_size)
            kv_data[p, 0, : e - s] = k_list[b][s:e]
            kv_data[p, 1, : e - s] = v_list[b][s:e]
            p += 1
    indptr = torch.tensor([0] + list(np.cumsum(pages_per)), dtype=torch.int32, device=DEV)
    # shuffled page indices (realistic, non-contiguous allocation) -- data placed accordingly
    perm = torch.randperm(n_pages, device=DEV)
    kv_data_perm = torch.empty_like(kv_data)
    kv_data_perm[perm] = kv_data
    del kv_data
    indices = perm.to(torch.int32)
    last = torch.tensor([L - (pp - 1) * page_size for L, pp in zip(lens, pages_per)],
                        dtype=torch.int32, device=DEV)
    for tc in (False, True):
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=tc)
        w.plan(indptr, indices, last, Hq, Hk, D, page_size, q_data_type=DT, kv_data_type=DT)
        kernels[f"FlashInfer{'-TC' if tc else ''}"] = (lambda w=w: w.run(q, kv_data_perm))

    # ---------------- FA2, contiguous padded cache
    q4 = q.unsqueeze(1)  # [bs, 1, Hq, D]
    if padded_ok:
        kernels["FA2"] = lambda: fa2_kvcache(q4, k_c, v_c, cache_seqlens=seqlens)

    # ---------------- FA2, paged (block size must be a multiple of 256)
    fpp = [math.ceil(L / fa2_page) for L in lens]
    max_blocks = max(fpp)
    nb = sum(fpp)
    k_p = torch.zeros(nb, fa2_page, Hk, D, dtype=DT, device=DEV)
    v_p = torch.zeros(nb, fa2_page, Hk, D, dtype=DT, device=DEV)
    bt = torch.zeros(bs, max_blocks, dtype=torch.int32, device=DEV)
    p = 0
    for b, L in enumerate(lens):
        for j in range(fpp[b]):
            s, e = j * fa2_page, min(L, (j + 1) * fa2_page)
            k_p[p, : e - s] = k_list[b][s:e]
            v_p[p, : e - s] = v_list[b][s:e]
            bt[b, j] = p
            p += 1
    kernels["FA2-paged256"] = lambda: fa2_kvcache(q4, k_p, v_p, cache_seqlens=seqlens, block_table=bt)

    # ---------------- FA3, contiguous padded cache
    if HAS_FA3 and padded_ok:
        kernels["FA3"] = lambda: fa3.flash_attn_with_kvcache(q4, k_c, v_c, cache_seqlens=seqlens)

    bytes_moved = (sum(lens) * 2 * Hk * D + 2 * bs * Hq * D) * 2  # K+V read, q read, o write (fp16)

    # reference output (fp32 math on the contiguous cache) for correctness
    ref = []
    for b, L in enumerate(lens):
        kk = k_list[b].float().repeat_interleave(Hq // Hk, dim=1)  # [L, Hq, D]
        vv = v_list[b].float().repeat_interleave(Hq // Hk, dim=1)
        s = torch.einsum("hd,lhd->hl", q[b].float(), kk) / math.sqrt(D)
        ref.append(torch.einsum("hl,lhd->hd", s.softmax(-1), vv))
    ref = torch.stack(ref)
    return kernels, bytes_moved, ref


def build_prefill(lens, num_kv_heads=32, page_size=16):
    bs = len(lens)
    Hq, Hk, D = NUM_QO_HEADS, num_kv_heads, HEAD_DIM
    total = sum(lens)
    q = torch.randn(total, Hq, D, dtype=DT, device=DEV)
    k = torch.randn(total, Hk, D, dtype=DT, device=DEV)
    v = torch.randn(total, Hk, D, dtype=DT, device=DEV)
    cu = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=DEV)
    maxL = max(lens)
    kernels = {}

    for backend in ("fa2", "fa3"):
        try:
            ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend=backend)
            w.plan(cu, cu, Hq, Hk, D, causal=True, q_data_type=DT, kv_data_type=DT)
            kernels[f"FlashInfer-{backend.upper()}"] = (lambda w=w: w.run(q, k, v))
        except Exception as e:  # noqa
            print(f"[warn] FlashInfer ragged backend={backend} failed: {e}")

    # paged prefill (what serving engines use)
    pages_per = [math.ceil(L / page_size) for L in lens]
    n_pages = sum(pages_per)
    kv_data = torch.zeros(n_pages, 2, page_size, Hk, D, dtype=DT, device=DEV)
    p = 0
    for b, L in enumerate(lens):
        off = int(cu[b])
        for j in range(pages_per[b]):
            s, e = j * page_size, min(L, (j + 1) * page_size)
            kv_data[p, 0, : e - s] = k[off + s: off + e]
            kv_data[p, 1, : e - s] = v[off + s: off + e]
            p += 1
    indptr = torch.tensor([0] + list(np.cumsum(pages_per)), dtype=torch.int32, device=DEV)
    indices = torch.arange(n_pages, dtype=torch.int32, device=DEV)
    last = torch.tensor([L - (pp - 1) * page_size for L, pp in zip(lens, pages_per)],
                        dtype=torch.int32, device=DEV)
    for backend in ("fa2", "fa3"):
        try:
            ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
            w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend=backend)
            w.plan(cu, indptr, indices, last, Hq, Hk, D, page_size, causal=True,
                   q_data_type=DT, kv_data_type=DT)
            kernels[f"FlashInfer-{backend.upper()}-paged"] = (lambda w=w: w.run(q, kv_data))
        except Exception as e:  # noqa
            print(f"[warn] FlashInfer paged backend={backend} failed: {e}")

    kernels["FA2"] = lambda: fa2_varlen(q, k, v, cu, cu, maxL, maxL, causal=True)
    if HAS_FA3:
        def _fa3():
            o = fa3.flash_attn_varlen_func(q, k, v, cu, cu, maxL, maxL, causal=True)
            return o[0] if isinstance(o, tuple) else o
        kernels["FA3"] = _fa3

    # causal attention FLOPs: QK^T and PV, only the lower triangle (incl. diagonal)
    flops = sum(4 * Hq * D * (L * (L + 1) // 2) for L in lens)
    # reference = FA2 output (fp16)
    ref = kernels["FA2"]().float()
    return kernels, flops, ref


# ----------------------------------------------------------------------------- main
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    peaks = gpu_peaks()
    print(json.dumps(peaks, indent=1))
    rows = []
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out.replace(".csv", "_gpu.json"), "w") as f:
        json.dump(peaks, f, indent=1)
    bw_peak = peaks["peak_bw_theoretical"]
    fl_peak = peaks["peak_fp16_dense"]

    seeds = list(range(args.seeds))
    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]
    mean_lens = [int(x) for x in args.mean_lens.split(",")]

    for bs in batch_sizes:
        for mean_len in mean_lens:
            for dist in args.dists.split(","):
                for seed in (seeds if dist != "constant" else [0]):
                    lens = gen_lengths(dist, bs, seed, mean_len, args.zipf_a)
                    common = dict(batch_size=bs, mean_len_target=mean_len, dist=dist, seed=seed,
                                  lens_mean=float(np.mean(lens)), lens_max=max(lens),
                                  lens_min=min(lens), lens_cv=float(np.std(lens) / np.mean(lens)),
                                  lens=" ".join(map(str, lens)))
                    if "decode" in args.modes:
                        for hname, hk in HEAD_CONFIGS.items():
                            if args.max_tokens and sum(lens) * hk * 2 * HEAD_DIM * 2 > args.max_kv_bytes:
                                continue
                            kernels, nbytes, ref = build_decode(lens, hk, args.page_size)
                            for kname, fn in kernels.items():
                                try:
                                    out = fn()
                                    out = out.reshape(ref.shape).float()
                                    err = (out - ref).abs().max().item()
                                    t, names = kernel_time_ms(fn, args.iters)
                                    tw = wall_time_ms(fn) if args.wall else float("nan")
                                except Exception as e:  # noqa
                                    print(f"[err] decode {kname} {hname} {dist}: {e}")
                                    continue
                                rows.append(dict(common, mode="decode", heads=hname, num_kv_heads=hk,
                                                 kernel=kname, time_ms=t, wall_ms=tw,
                                                 bytes=nbytes, flops=float("nan"),
                                                 bw_TBps=nbytes / (t / 1e3) / 1e12,
                                                 bw_util=nbytes / (t / 1e3) / bw_peak,
                                                 bw_util_h100sxm=nbytes / (t / 1e3) / H100_SXM_BW,
                                                 flops_util=float("nan"), max_abs_err=err,
                                                 cuda_kernels=";".join(names)))
                                print(f"decode bs={bs} L={mean_len} {dist:8s} s{seed} {hname:6s} {kname:14s} "
                                      f"{t*1e3:8.1f}us  bw={rows[-1]['bw_util']*100:5.1f}%  err={err:.2e}",
                                      flush=True)
                            del kernels, ref
                            torch.cuda.empty_cache()
                    if "prefill" in args.modes:
                        if args.max_prefill_tokens and sum(lens) > args.max_prefill_tokens:
                            print(f"[info] prefill skipped: {sum(lens)} tokens > {args.max_prefill_tokens}")
                            continue
                        kernels, flops, ref = build_prefill(lens, 32, args.page_size)
                        for kname, fn in kernels.items():
                            try:
                                out = fn().float()
                                err = (out - ref).abs().max().item()
                                t, names = kernel_time_ms(fn, args.iters)
                                tw = wall_time_ms(fn) if args.wall else float("nan")
                            except Exception as e:  # noqa
                                print(f"[err] prefill {kname} {dist}: {e}")
                                continue
                            rows.append(dict(common, mode="prefill", heads="MHA", num_kv_heads=32,
                                             kernel=kname, time_ms=t, wall_ms=tw,
                                             bytes=float("nan"), flops=flops,
                                             bw_TBps=float("nan"), bw_util=float("nan"),
                                             bw_util_h100sxm=float("nan"),
                                             flops_util=flops / (t / 1e3) / fl_peak,
                                             flops_util_h100sxm=flops / (t / 1e3) / H100_SXM_FP16_DENSE,
                                             TFLOPs=flops / (t / 1e3) / 1e12,
                                             max_abs_err=err, cuda_kernels=";".join(names)))
                            print(f"prefill bs={bs} L={mean_len} {dist:8s} s{seed} MHA    {kname:20s} "
                                  f"{t*1e3:8.1f}us  flops={rows[-1]['flops_util']*100:5.1f}%  err={err:.2e}",
                                  flush=True)
                        del kernels, ref
                        torch.cuda.empty_cache()
                    # write incrementally
                    import pandas as pd
                    pd.DataFrame(rows).to_csv(args.out, index=False)
    import pandas as pd
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("DONE", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/fig8.csv")
    ap.add_argument("--modes", default="decode,prefill")
    ap.add_argument("--dists", default="constant,uniform,skewed")
    ap.add_argument("--batch-sizes", default="16")
    ap.add_argument("--mean-lens", default="1024")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--zipf-a", type=float, default=1.2)
    ap.add_argument("--page-size", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--wall", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--max-kv-bytes", type=float, default=9e9)
    ap.add_argument("--max-prefill-tokens", type=int, default=0)
    run(ap.parse_args())
