"""
Adaptive attention dispatch -- step 1: systematic kernel-timing grid on H100.

For each workload (phase, batch size, length distribution, mean length, seed, head config) we
build the SAME K/V data in every layout a candidate kernel needs, check every candidate against
an fp32 reference, then measure
  gpu_us    : pure GPU time of one call (all kernels of the call, e.g. split-KV + merge),
              L2 flushed before each call, host launch latency hidden behind a sleep kernel,
              timed with CUDA events (median over --iters calls)
  plan_us   : host wall time of plan() (incl. synchronisation), FlashInfer only (0 for FA)
  launch_us : host time for the run() call to return (Python + launch), GPU kept busy
  eager_us  : per-call time of 20 back-to-back eager calls (host and GPU overlapped)

Decode candidates (fp16, head_dim 128, 32 query heads):
  FI-CC, FI-TC        FlashInfer CUDA-core / tensor-core decode, page 16, shuffled pages, normal plan
  FI-CC-G, FI-TC-G    same, but wrapper in CUDA-graph mode (use_cuda_graph=True). This is the plan
                      SGLang uses under CUDA graphs: split-KV is forced and the grid is padded.
  FI-CC[-G]-p256, FI-TC[-G]-p256  FlashInfer on page-256 cache *shared* with FA2-paged256
  FA2, FA3            contiguous padded cache [bs, maxL] (flash_attn_with_kvcache)
  FA2-paged256        FA2 paged cache (block 256)
Prefill candidates (causal, ragged q=k=v lengths):
  FI-R-FA2, FI-R-FA3  FlashInfer BatchPrefillWithRaggedKVCacheWrapper, backend fa2 / fa3
  FA2, FA3            flash_attn_varlen_func
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import bench_fig8 as B  # noqa: E402  (gen_lengths, flush_l2)

import flashinfer  # noqa: E402
from flash_attn import flash_attn_with_kvcache as fa2_kvcache  # noqa: E402
from flash_attn import flash_attn_varlen_func as fa2_varlen  # noqa: E402
import flash_attn_interface as fa3  # noqa: E402
from fastpath import FastRun  # noqa: E402

DEV, DT, D, HQ = "cuda", torch.float16, 128, 32
HEADS = {"MHA": 32, "GQA-4": 8, "GQA-8": 4}
WS_BYTES = 256 * 1024 * 1024


# ----------------------------------------------------------------------------- workloads
def gen_lengths(dist, bs, seed, mean_len, sigma=1.0):
    """constant / uniform / skewed come from Exp1 (bench_fig8.gen_lengths).
    lognormal: 'realistic' serving context lengths. ShareGPT prompt+response lengths are
    heavy-tailed, roughly log-normal with CV ~ 1-1.5 (vLLM paper reports mean input 161, output 338
    tokens, with long tails). We use sigma=1.0 (CV = sqrt(e^1 - 1) = 1.31), rescaled so that the
    *distribution* mean is mean_len (the batch mean varies, unlike Exp1's skewed which is rescaled
    exactly), clipped to [16, 32*mean_len]."""
    if dist != "lognormal":
        return B.gen_lengths(dist, bs, seed, mean_len)
    rng = np.random.default_rng(10_000 + seed)
    mu = math.log(mean_len) - sigma ** 2 / 2
    lens = np.exp(rng.normal(mu, sigma, bs))
    lens = np.clip(np.round(lens), 16, 32 * mean_len).astype(np.int64)
    return [int(x) for x in lens]


# ----------------------------------------------------------------------------- timing
_SLEEP_CYC = int(1.5e6)  # ~0.75 ms at 1.98 GHz: hides host launch latency of every candidate


def gpu_time_us(fn, iters, sleep_cyc=_SLEEP_CYC):
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for _ in range(3):
        B.flush_l2()
        fn()
    torch.cuda.synchronize()
    for i in range(iters):
        B.flush_l2()
        torch.cuda._sleep(sleep_cyc)
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    ts = [s.elapsed_time(e) * 1e3 for s, e in zip(st, en)]
    return float(np.median(ts)), float(np.min(ts))


def launch_us(fn, reps=20):
    ts = []
    for _ in range(reps):
        torch.cuda._sleep(_SLEEP_CYC)  # keep the GPU busy so run() never blocks
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e6)
        torch.cuda.synchronize()
    return float(np.median(ts))


def eager_us(fn, n=20, reps=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6 / n)
    return float(np.median(ts))


def plan_us(plan, reps=10):
    plan()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        plan()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(ts))


# ----------------------------------------------------------------------------- decode
_WS = {}


def ws(name):
    if name not in _WS:
        _WS[name] = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
    return _WS[name]


def paged_layout(lens, page, k_tok, v_tok, shuffle, separate):
    """Scatter token-major K/V ([total, Hk, D]) into a paged cache. Returns cache, indptr, indices,
    last_page_len (int32, cuda) and per-request page table (list)."""
    lens_np = np.asarray(lens, dtype=np.int64)
    pages_per = (lens_np + page - 1) // page
    n_pages = int(pages_per.sum())
    indptr = np.concatenate([[0], np.cumsum(pages_per)])
    perm = torch.randperm(n_pages, device=DEV) if shuffle else torch.arange(n_pages, device=DEV)
    # logical page / slot of every token
    req = np.repeat(np.arange(len(lens)), lens_np)
    pos = np.arange(lens_np.sum()) - np.repeat(np.concatenate([[0], np.cumsum(lens_np)[:-1]]), lens_np)
    lpage = torch.from_numpy(indptr[req] + pos // page).to(DEV)
    slot = torch.from_numpy(pos % page).to(DEV)
    ppage = perm[lpage]
    Hk = k_tok.shape[1]
    if separate:  # (k_cache, v_cache) each [n_pages, page, Hk, D]  (FA2 block layout == FI NHD tuple)
        kc = torch.zeros(n_pages, page, Hk, D, dtype=DT, device=DEV)
        vc = torch.zeros_like(kc)
        kc[ppage, slot] = k_tok
        vc[ppage, slot] = v_tok
        cache = (kc, vc)
    else:  # FlashInfer single tensor [n_pages, 2, page, Hk, D]
        cache = torch.zeros(n_pages, 2, page, Hk, D, dtype=DT, device=DEV)
        cache[ppage, 0, slot] = k_tok
        cache[ppage, 1, slot] = v_tok
    indices = perm.to(torch.int32)
    last = lens_np - (pages_per - 1) * page
    t = lambda a: torch.as_tensor(a, dtype=torch.int32, device=DEV)  # noqa: E731
    return cache, t(indptr), indices, t(last), n_pages


def fi_decode(cache, indptr, indices, last, n_pages, Hk, page, tc, graph, q, tag):
    bs = q.shape[0]
    if graph:
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws(tag), "NHD", use_cuda_graph=True, use_tensor_cores=tc,
            paged_kv_indptr_buffer=torch.empty(bs + 1, dtype=torch.int32, device=DEV),
            paged_kv_indices_buffer=torch.empty(n_pages, dtype=torch.int32, device=DEV),
            paged_kv_last_page_len_buffer=torch.empty(bs, dtype=torch.int32, device=DEV))
    else:
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws(tag), "NHD", use_tensor_cores=tc)

    if isinstance(cache, tuple):
        kk, vv = cache
    else:
        kk, vv = cache[:, 0], cache[:, 1]
    fr = FastRun(w, "decode")

    def plan():
        w.plan(indptr, indices, last, HQ, Hk, D, page, q_data_type=DT, kv_data_type=DT)
    plan()
    fr.capture(q, kk, vv)
    return plan, (lambda: w.run(q, cache)), (lambda: fr(q, kk, vv))


def build_decode(lens, Hk, max_padded_bytes, ref_rows=8):
    bs = len(lens)
    total = sum(lens)
    q = torch.randn(bs, HQ, D, dtype=DT, device=DEV)
    k_tok = torch.randn(total, Hk, D, dtype=DT, device=DEV)
    v_tok = torch.randn(total, Hk, D, dtype=DT, device=DEV)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    cands = {}  # name -> (plan_fn or None, run_fn)

    c16, ip16, ix16, lp16, np16 = paged_layout(lens, 16, k_tok, v_tok, True, False)
    for tc in (False, True):
        for g in (False, True):
            nm = f"FI-{'TC' if tc else 'CC'}{'-G' if g else ''}"
            cands[nm] = fi_decode(c16, ip16, ix16, lp16, np16, Hk, 16, tc, g, q, nm)

    (kp, vp), ip256, ix256, lp256, np256 = paged_layout(lens, 256, k_tok, v_tok, True, True)
    for tc in (False, True):
        for g in (False, True):
            nm = f"FI-{'TC' if tc else 'CC'}{'-G' if g else ''}-p256"
            cands[nm] = fi_decode((kp, vp), ip256, ix256, lp256, np256, Hk, 256, tc, g, q, nm)
    # FA2 block table from the same page-256 layout
    pp = [math.ceil(L / 256) for L in lens]
    bt = torch.zeros(bs, max(pp), dtype=torch.int32, device=DEV)
    ix = ix256.cpu().numpy()
    off = 0
    for b, n in enumerate(pp):
        bt[b, :n] = torch.from_numpy(ix[off:off + n])
        off += n
    seqlens = torch.tensor(lens, dtype=torch.int32, device=DEV)
    q4 = q.unsqueeze(1)
    cands["FA2-paged256"] = (None, lambda: fa2_kvcache(q4, kp, vp, cache_seqlens=seqlens, block_table=bt), None)

    maxL = max(lens)
    if bs * maxL * Hk * D * 2 * 2 <= max_padded_bytes:
        kc = torch.zeros(bs, maxL, Hk, D, dtype=DT, device=DEV)
        vc = torch.zeros_like(kc)
        req = torch.from_numpy(np.repeat(np.arange(bs), lens)).to(DEV)
        pos = torch.from_numpy(np.arange(total) - np.repeat(starts, lens)).to(DEV)
        kc[req, pos] = k_tok
        vc[req, pos] = v_tok
        cands["FA2"] = (None, lambda: fa2_kvcache(q4, kc, vc, cache_seqlens=seqlens), None)
        cands["FA3"] = (None, lambda: fa3.flash_attn_with_kvcache(q4, kc, vc, cache_seqlens=seqlens), None)

    # fp32 reference on a subset of requests
    rows = sorted(set(np.linspace(0, bs - 1, min(bs, ref_rows)).round().astype(int).tolist()))
    ref = {}
    g = HQ // Hk
    for b in rows:
        s, L = starts[b], lens[b]
        kk = k_tok[s:s + L].float().repeat_interleave(g, dim=1)
        vv = v_tok[s:s + L].float().repeat_interleave(g, dim=1)
        sc = torch.einsum("hd,lhd->hl", q[b].float(), kk) / math.sqrt(D)
        ref[b] = torch.einsum("hl,lhd->hd", sc.softmax(-1), vv)
    del k_tok, v_tok

    def check(out):
        out = out.reshape(bs, HQ, D).float()
        return max((out[b] - r).abs().max().item() for b, r in ref.items())
    nbytes = (total * 2 * Hk * D + 2 * bs * HQ * D) * 2
    return cands, check, nbytes


# ----------------------------------------------------------------------------- prefill
def build_prefill(lens, Hk):
    total = sum(lens)
    q = torch.randn(total, HQ, D, dtype=DT, device=DEV)
    k = torch.randn(total, Hk, D, dtype=DT, device=DEV)
    v = torch.randn(total, Hk, D, dtype=DT, device=DEV)
    cu = torch.tensor([0] + list(np.cumsum(lens)), dtype=torch.int32, device=DEV)
    maxL = max(lens)
    cands = {}
    for backend in ("fa2", "fa3"):
        nm = f"FI-R-{backend.upper()}"
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws(nm), "NHD", backend=backend)
        fr = FastRun(w, "ragged")

        def plan(w=w, fr=fr):
            w.plan(cu, cu, HQ, Hk, D, causal=True, q_data_type=DT, kv_data_type=DT)
        plan()
        fr.capture(q, k, v)
        cands[nm] = (plan, (lambda w=w: w.run(q, k, v)), (lambda fr=fr: fr(q, k, v)))
    cands["FA2"] = (None, lambda: fa2_varlen(q, k, v, cu, cu, maxL, maxL, causal=True), None)

    def _fa3():
        o = fa3.flash_attn_varlen_func(q, k, v, cu, cu, maxL, maxL, causal=True)
        return o[0] if isinstance(o, tuple) else o
    cands["FA3"] = (None, _fa3, None)
    # fp32 reference on a few requests (first, last, longest), causal
    pick = sorted({0, len(lens) - 1, int(np.argmax(lens))})
    ref = {}
    g = HQ // Hk
    for b in pick:
        s, L = int(cu[b]), lens[b]
        if L > 4096:
            continue
        qq = q[s:s + L].float()
        kk = k[s:s + L].float().repeat_interleave(g, dim=1)
        vv = v[s:s + L].float().repeat_interleave(g, dim=1)
        sc = torch.einsum("qhd,khd->hqk", qq, kk) / math.sqrt(D)
        sc.masked_fill_(torch.triu(torch.ones(L, L, dtype=torch.bool, device=DEV), 1), float("-inf"))
        ref[(s, L)] = torch.einsum("hqk,khd->qhd", sc.softmax(-1), vv)

    def check(out):
        out = out.float()
        return max([(out[s:s + L] - r).abs().max().item() for (s, L), r in ref.items()] or [float("nan")])
    flops = sum(4 * HQ * D * (L * (L + 1) // 2) for L in lens)
    return cands, check, flops


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="decode")
    ap.add_argument("--heads", default="MHA,GQA-4,GQA-8")
    ap.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--mean-lens", default="128,256,512,1024,2048,4096,8192")
    ap.add_argument("--dists", default="constant,uniform,skewed")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--seeds-uniform", type=int, default=2, help="use the first N seeds for uniform")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--max-kv-bytes", type=float, default=6e9)
    ap.add_argument("--max-padded-bytes", type=float, default=10e9)
    ap.add_argument("--max-prefill-tokens", type=int, default=262144)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th workload starting at i")
    ap.add_argument("--err-tol", type=float, default=2e-2)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    si, sn = map(int, a.shard.split("/"))
    seeds = [int(s) for s in a.seeds.split(",")]
    work = []
    for mode in a.modes.split(","):
        for bs in map(int, a.batch_sizes.split(",")):
            for L in map(int, a.mean_lens.split(",")):
                for dist in a.dists.split(","):
                    ss = [seeds[0]] if dist == "constant" else (seeds[:a.seeds_uniform] if dist == "uniform" else seeds)
                    for seed in ss:
                        for h in a.heads.split(","):
                            work.append((mode, bs, L, dist, seed, h))
    work = work[si::sn]
    print(f"{len(work)} workloads in this shard", flush=True)
    done = set()
    rows = []
    if os.path.exists(a.out):  # resume
        old = pd.read_csv(a.out)
        rows = old.to_dict("records")
        done = set(zip(old["mode"], old.batch_size, old.mean_len_target, old.dist, old.seed, old.heads))
    t_start = time.time()
    for wi, (mode, bs, L, dist, seed, h) in enumerate(work):
        if (mode, bs, L, dist, seed, h) in done:
            continue
        Hk = HEADS[h]
        lens = gen_lengths(dist, bs, seed, L)
        total = sum(lens)
        if mode == "decode" and total * Hk * D * 2 * 2 > a.max_kv_bytes:
            continue
        if mode == "prefill" and total > a.max_prefill_tokens:
            continue
        common = dict(mode=mode, batch_size=bs, mean_len_target=L, dist=dist, seed=seed, heads=h,
                      num_kv_heads=Hk, group=HQ // Hk, lens_sum=total, lens_mean=float(np.mean(lens)),
                      lens_max=max(lens), lens_min=min(lens), lens_cv=float(np.std(lens) / np.mean(lens)),
                      lens=" ".join(map(str, lens)))
        try:
            if mode == "decode":
                cands, check, work_amt = build_decode(lens, Hk, a.max_padded_bytes)
            else:
                cands, check, work_amt = build_prefill(lens, Hk)
        except torch.cuda.OutOfMemoryError as e:
            print("[oom-build]", common, e, flush=True)
            torch.cuda.empty_cache()
            continue
        for kn, (plan, fn, ffn) in cands.items():
            try:
                o1 = fn()
                err = check(o1)
                ok = bool(err <= a.err_tol) if not math.isnan(err) else True
                lu = launch_us(fn)
                # the sleep kernel must outlast the host launch time, otherwise GPU idle time leaks
                # into the measurement (happened on a node with a 4.5x slower host)
                g_med, g_min = gpu_time_us(fn, a.iters, max(_SLEEP_CYC, int(3 * lu * 2000)))
                eu = eager_us(fn)
                pu = plan_us(plan) if plan is not None else 0.0
                if ffn is not None:  # fast path: must be bit-identical, same kernel
                    fast_same = bool(torch.equal(ffn(), o1))
                    luf, euf = launch_us(ffn), eager_us(ffn)
                else:
                    fast_same, luf, euf = None, lu, eu
            except Exception as e:  # noqa
                print(f"[err] {mode} {h} bs={bs} L={L} {dist} {kn}: {e}", flush=True)
                continue
            r = dict(common, kernel=kn, gpu_us=g_med, gpu_us_min=g_min, launch_us=lu, eager_us=eu,
                     plan_us=pu, launch_fast_us=luf, eager_fast_us=euf, fast_identical=fast_same,
                     max_abs_err=err, correct=ok)
            if mode == "decode":
                r["bytes"] = work_amt
            else:
                r["flops"] = work_amt
            rows.append(r)
            print(f"{mode} {h:5s} bs={bs:3d} L={L:5d} {dist:9s} s{seed} {kn:13s} gpu={g_med:9.1f} "
                  f"launch={lu:6.1f}/{luf:5.1f} eager={eu:8.1f}/{euf:8.1f} plan={pu:7.1f} err={err:.1e}{'' if ok else ' WRONG'}",
                  flush=True)
        del cands, check
        torch.cuda.empty_cache()
        if wi % 5 == 0:
            pd.DataFrame(rows).to_csv(a.out, index=False)
            print(f"[progress] {wi+1}/{len(work)}  {time.time()-t_start:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
