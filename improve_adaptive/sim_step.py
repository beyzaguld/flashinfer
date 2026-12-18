"""
Simulated serving decode steps for Llama-3.1-8B shapes (32 layers, 32 q heads, 8 kv heads,
head_dim 128, hidden 4096, MLP 14336, fp16) on one H100.

A serving-like trace (Poisson arrivals with a time-varying rate, log-normal prompt and output
lengths, admission limited by max batch and a KV-token budget) yields, per decode step, the
batch of running requests and their KV lengths. KV pages are allocated per request from a
shuffled free list (page ids persist while a request runs), like a real paged KV cache.

For each step every policy is executed and timed end-to-end on the host:
    sync -> [dispatcher decision] -> plan once (reused by all layers) -> 32 x layer -> sync
A layer = QKV GEMM, attention, O GEMM, gate/up GEMM, SiLU*mul, down GEMM (--gemm 1), or only the
attention call (--gemm 0). Weights and the KV pool are shared by all layers (each is far larger
than the 50 MB L2, so this does not create cache reuse) -- except that small batches' KV would fit in
L2, so layers cycle over NCOPY=8 KV pools with the same page table. Eager mode launches everything from
Python; graph mode replays one CUDA graph per (batch size, kernel variant) holding all 32
layers, captured before the step is timed (as SGLang captures at start-up); plan() runs outside
the graph every step, as in SGLang.

Pools (KV layout fixed for the whole run, so every candidate reads the *same* cache):
  p16 : FlashInfer page 16          candidates FI-CC, FI-TC (eager) / FI-CC-G, FI-TC-G (graph)
  p256: shared page-256 (K, V)      candidates FI-CC-p256, FI-TC-p256, FA2-paged256 (+ -G for FI)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flashinfer  # noqa: E402
from flash_attn import flash_attn_with_kvcache as fa2_kvcache  # noqa: E402
from fastpath import FastRun  # noqa: E402
from dispatcher import Dispatcher  # noqa: E402

DEV, DT = "cuda", torch.float16
HID, HQ, HK, D, INTER, NL = 4096, 32, 8, 128, 14336, 32
MAX_CTX = 12288
# layer l reads KV copy l % NCOPY (same page table, different memory), so that small batches cannot
# keep their KV resident in the 50 MB L2 across layers (a real model has 32 distinct KV caches)
NCOPY = 8


# ----------------------------------------------------------------------------- trace
def make_trace(steps, seed, max_bs, budget):
    rng = np.random.default_rng(seed)
    # arrival rate per step: idle -> burst -> drain -> medium -> heavy burst -> tail
    # rising load then drain; gives a roughly even spread of batch sizes over 1..256
    phases = [(0.15, 0.01), (0.15, 0.05), (0.15, 0.15), (0.15, 0.4), (0.15, 1.0), (0.25, 0.0)]
    rate = np.concatenate([np.full(int(f * steps), r) for f, r in phases])
    rate = np.pad(rate, (0, steps - rate.size), constant_values=0.0)

    def lognorm(mean, sigma, lo, hi):
        mu = math.log(mean) - sigma ** 2 / 2
        return int(np.clip(round(rng.lognormal(mu, sigma)), lo, hi))
    queue, running, out, rid = [], {}, [], 0
    for t in range(steps):
        for _ in range(rng.poisson(rate[t])):
            queue.append((rid, lognorm(900, 1.0, 32, 8192), lognorm(300, 0.9, 16, 2048)))
            rid += 1
        used = sum(c + r for c, r in running.values())
        while queue and len(running) < max_bs and used + queue[0][1] + queue[0][2] <= budget:
            r, p, o = queue.pop(0)
            running[r] = [p, o]
            used += p + o
        if running:
            out.append((t, list(running.keys()), [c + 1 for c, _ in running.values()]))
        for r in list(running):
            running[r][0] += 1
            running[r][1] -= 1
            if running[r][1] <= 0:
                del running[r]
    return out


class Pager:
    def __init__(self, n_pages, page, seed):
        self.free = list(np.random.default_rng(seed).permutation(n_pages))
        self.page = page
        self.tab = {}

    def step(self, rids, lens):
        alive = set(rids)
        for r in list(self.tab):
            if r not in alive:
                self.free.extend(self.tab.pop(r))
        for r, L in zip(rids, lens):
            pg = self.tab.setdefault(r, [])
            need = -(-L // self.page)
            while len(pg) < need:
                pg.append(self.free.pop())
        pp = [len(self.tab[r]) for r in rids]
        indptr = np.concatenate([[0], np.cumsum(pp)]).astype(np.int32)
        indices = np.concatenate([self.tab[r] for r in rids]).astype(np.int32)
        last = np.array([L - (n - 1) * self.page for L, n in zip(lens, pp)], dtype=np.int32)
        return indptr, indices, last, pp


def block_table(indices, pp, width):
    pp = np.asarray(pp)
    bt = np.zeros((pp.size, width), dtype=np.int32)
    bt[np.arange(width)[None, :] < pp[:, None]] = indices  # row-major order == concatenation order
    return bt


# ----------------------------------------------------------------------------- model pieces
class Model:
    def __init__(self, gemm, max_bs):
        self.gemm = gemm
        g = torch.Generator(device=DEV).manual_seed(0)
        s = 0.02
        self.wqkv = torch.randn(HID, (HQ + 2 * HK) * D, device=DEV, dtype=DT, generator=g) * s
        self.wo = torch.randn(HQ * D, HID, device=DEV, dtype=DT, generator=g) * s
        self.wgu = torch.randn(HID, 2 * INTER, device=DEV, dtype=DT, generator=g) * s
        self.wd = torch.randn(INTER, HID, device=DEV, dtype=DT, generator=g) * s
        self.x = torch.randn(max_bs, HID, device=DEV, dtype=DT, generator=g)
        self.q = torch.randn(max_bs, HQ, D, device=DEV, dtype=DT, generator=g)

    def layers(self, bs, attn):
        x, q = self.x[:bs], self.q[:bs]
        for li in range(NL):
            if self.gemm:
                torch.matmul(x, self.wqkv)
            o = attn(q, li % NCOPY)
            if self.gemm:
                h = torch.matmul(o.view(bs, HQ * D), self.wo)
                gu = torch.matmul(h, self.wgu)
                a = torch.nn.functional.silu(gu[:, :INTER]) * gu[:, INTER:]
                torch.matmul(a, self.wd)


_WS = {}


def ws(key):
    if key not in _WS:
        _WS[key] = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    return _WS[key]


# ----------------------------------------------------------------------------- executors
class EagerFI:
    def __init__(self, cache, page, tc, fast):
        self.w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws(("e", page, tc)), "NHD", use_tensor_cores=tc)
        self.fr = FastRun(self.w, "decode")
        self.cache, self.page, self.fast = cache, page, fast
        self.kv = [c if isinstance(c, tuple) else (c[:, 0], c[:, 1]) for c in cache]

    def step(self, model, bs, indptr, indices, last, q_dummy):
        w = self.w
        w.plan(torch.from_numpy(indptr), torch.from_numpy(indices), torch.from_numpy(last), HQ, HK, D,
               self.page, q_data_type=DT, kv_data_type=DT)
        kv = self.kv
        if self.fast:
            self.fr.capture(q_dummy[:bs], kv[0][0], kv[0][1], dry=True)
            fr = self.fr
            model.layers(bs, lambda q, i: fr(q, kv[i][0], kv[i][1]))
        else:
            cache = self.cache
            model.layers(bs, lambda q, i: w.run(q, cache[i]))


class EagerFA2:
    def __init__(self, cache):
        self.cache = cache

    def step(self, model, bs, indptr, indices, last, q_dummy, lens=None, pp=None):
        bt = torch.from_numpy(block_table(indices, pp, max(pp))).to(DEV, non_blocking=True)
        sl = torch.tensor(lens, dtype=torch.int32).to(DEV, non_blocking=True)
        c = self.cache
        model.layers(bs, lambda q, i: fa2_kvcache(q.unsqueeze(1), c[i][0], c[i][1], cache_seqlens=sl,
                                                  block_table=bt).squeeze(1))


class GraphVariant:
    """One CUDA graph per batch size holding all 32 layers."""

    def __init__(self, kind, cache, page, tc, max_pages, pool):
        self.kind, self.cache, self.page, self.tc = kind, cache, page, tc
        self.max_pages, self.pool = max_pages, pool
        self.g = {}

    def _prepare(self, model, bs, indptr, indices, last, lens, pp):
        if self.kind == "fi":
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                ws(("g", self.page, self.tc)), "NHD", use_cuda_graph=True, use_tensor_cores=self.tc,
                paged_kv_indptr_buffer=torch.empty(bs + 1, dtype=torch.int32, device=DEV),
                paged_kv_indices_buffer=torch.empty(self.max_pages, dtype=torch.int32, device=DEV),
                paged_kv_last_page_len_buffer=torch.empty(bs, dtype=torch.int32, device=DEV))
            st = dict(w=w)
            self._plan(st, bs, indptr, indices, last, lens, pp)
            cache = self.cache
            attn = lambda q, i: w.run(q, cache[i])  # noqa: E731
        else:
            st = dict(bt=torch.zeros(bs, MAX_CTX // 256 + 1, dtype=torch.int32, device=DEV),
                      sl=torch.ones(bs, dtype=torch.int32, device=DEV))
            self._plan(st, bs, indptr, indices, last, lens, pp)
            c = self.cache
            bt, sl = st["bt"], st["sl"]
            attn = lambda q, i: fa2_kvcache(q.unsqueeze(1), c[i][0], c[i][1], cache_seqlens=sl,  # noqa: E731
                                            block_table=bt).squeeze(1)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                model.layers(bs, attn)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            model.layers(bs, attn)
        torch.cuda.synchronize()
        st["graph"] = g
        self.g[bs] = st

    def _plan(self, st, bs, indptr, indices, last, lens, pp):
        if self.kind == "fi":
            st["w"].plan(torch.from_numpy(indptr), torch.from_numpy(indices), torch.from_numpy(last), HQ, HK, D,
                         self.page, q_data_type=DT, kv_data_type=DT)
        else:
            st["bt"].copy_(torch.from_numpy(block_table(indices, pp, st["bt"].shape[1])), non_blocking=True)
            st["sl"].copy_(torch.tensor(lens, dtype=torch.int32), non_blocking=True)

    def ensure(self, model, bs, *a):
        if bs not in self.g:
            self._prepare(model, bs, *a)

    def step(self, model, bs, indptr, indices, last, lens, pp):
        st = self.g[bs]
        self._plan(st, bs, indptr, indices, last, lens, pp)
        st["graph"].replay()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="p16", choices=["p16", "p256"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gemm", type=int, default=1)
    ap.add_argument("--max-bs", type=int, default=256)
    ap.add_argument("--budget", type=int, default=262144, help="KV token budget")
    ap.add_argument("--models", default=os.path.join(HERE, "models.json"))
    ap.add_argument("--graph", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1, help="time every k-th step only")
    a = ap.parse_args()
    torch.manual_seed(0)
    trace = make_trace(a.steps, a.seed, a.max_bs, a.budget)
    print(f"trace: {len(trace)} steps, bs range {min(len(t[1]) for t in trace)}-{max(len(t[1]) for t in trace)}, "
          f"max ctx {max(max(t[2]) for t in trace)}", flush=True)
    page = 16 if a.pool == "p16" else 256
    n_pages = (a.budget + a.max_bs * page) // page + 8
    if a.pool == "p16":
        cache = [torch.randn(n_pages, 2, page, HK, D, device=DEV, dtype=DT) for _ in range(NCOPY)]
    else:
        cache = [(torch.randn(n_pages, page, HK, D, device=DEV, dtype=DT),
                  torch.randn(n_pages, page, HK, D, device=DEV, dtype=DT)) for _ in range(NCOPY)]
    model = Model(a.gemm, a.max_bs)
    pool = torch.cuda.graph_pool_handle()
    sfx = "" if a.pool == "p16" else "-p256"

    eager = {f"FI-CC{sfx}": (EagerFI(cache, page, False, False), EagerFI(cache, page, False, True)),
             f"FI-TC{sfx}": (EagerFI(cache, page, True, False), EagerFI(cache, page, True, True))}
    graph = {f"FI-CC-G{sfx}": GraphVariant("fi", cache, page, False, n_pages, pool),
             f"FI-TC-G{sfx}": GraphVariant("fi", cache, page, True, n_pages, pool)}
    if a.pool == "p256":
        fa = EagerFA2(cache)
        eager["FA2-paged256"] = (fa, fa)
        graph["FA2-paged256"] = GraphVariant("fa2", cache, page, None, n_pages, pool)

    with open(a.models) as f:
        mj = json.load(f)
    disp_e = Dispatcher.load(a.models, f"decode_{a.pool}_eager")
    disp_g = Dispatcher.load(a.models, f"decode_{a.pool}_graph")
    print("dispatchers:", mj[f"decode_{a.pool}_eager"].get("desc"), "|", mj[f"decode_{a.pool}_graph"].get("desc"))
    default_e = f"FI-TC{sfx}" if HQ // HK >= 4 else f"FI-CC{sfx}"   # SGLang: tensor cores iff group >= 4
    default_g = f"FI-TC-G{sfx}" if HQ // HK >= 4 else f"FI-CC-G{sfx}"

    # policies: name -> (mode, chooser) ; chooser(lens) -> (variant, fast)
    pol = {}
    for k in eager:
        pol[f"E:{k}"] = ("eager", lambda lens, k=k: (k, False))
        if k.startswith("FI"):
            pol[f"E:{k}+fast"] = ("eager", lambda lens, k=k: (k, True))
    pol["E:Adaptive+fast"] = ("eager", lambda lens: (disp_e.choose(lens, HQ, HK), True))
    if a.graph:
        for k in graph:
            pol[f"G:{k}"] = ("graph", lambda lens, k=k: (k, None))
        pol["G:Adaptive"] = ("graph", lambda lens: (disp_g.choose(lens, HQ, HK), None))
    print("policies:", list(pol), "defaults:", default_e, default_g, flush=True)

    # dispatcher cost, hot loop on this host, for a few trace batches
    import timeit
    for (_, _, lens) in [trace[len(trace) // 10], trace[len(trace) // 2], max(trace, key=lambda t: len(t[2]))]:
        us = timeit.timeit(lambda: disp_g.choose(lens, HQ, HK), number=2000) / 2000 * 1e6
        print(f"[dispatch-overhead] bs={len(lens)} hot-loop {us:.1f} us per decision", flush=True)
    pager = Pager(n_pages, page, a.seed)
    qd = model.q
    rows = []
    t_all = time.time()
    for si, (t, rids, lens) in enumerate(trace):
        indptr, indices, last, pp = pager.step(rids, lens)
        if si % a.every:
            continue
        bs = len(lens)
        if a.graph:
            for gv in graph.values():
                gv.ensure(model, bs, indptr, indices, last, lens, pp)
        rec = dict(step=t, batch_size=bs, lens_sum=int(sum(lens)), lens_mean=float(np.mean(lens)),
                   lens_max=int(max(lens)), lens_cv=float(np.std(lens) / np.mean(lens)))
        for name, (mode, chooser) in pol.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            var, fast = chooser(lens)
            t1 = time.perf_counter()
            if mode == "eager":
                ex = eager[var][1 if fast else 0]
                if isinstance(ex, EagerFA2):
                    ex.step(model, bs, indptr, indices, last, qd, lens, pp)
                else:
                    ex.step(model, bs, indptr, indices, last, qd)
            else:
                graph[var].step(model, bs, indptr, indices, last, lens, pp)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            rec[f"{name}|us"] = (t2 - t0) * 1e6
            if "Adaptive" in name:
                rec[f"{name}|choice"] = var
                rec[f"{name}|disp_us"] = (t1 - t0) * 1e6
        rows.append(rec)
        if si % 50 == 0:
            print(f"step {si}/{len(trace)} bs={bs} " + " ".join(
                f"{k.split('|')[0]}={v/1e3:.2f}ms" for k, v in rec.items() if k.endswith("|us")),
                f"[{time.time()-t_all:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
