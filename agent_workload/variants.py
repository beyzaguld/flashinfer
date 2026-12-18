"""
Attention variants for shared-prefix (agent) batches on FlashInfer 0.2.0.post1 + FlashAttention.

All variants compute exactly the same thing: for every request r (decode: 1 query token,
append: qo_len query tokens) attention over its full KV = concat(path node KV) + suffix KV.
They differ only in how the KV cache is laid out and how the work is split into kernels.

  FA3-padded        contiguous [bs, maxL, Hkv, D] cache, prefix *duplicated* per request (FA's best layout)
  FA2-paged         FA2 paged KV (block 256), prefix blocks shared through the block table
                    (vLLM-style prefix caching, no prefix-aware kernel)
  FI-flat-{cc,tc}   FlashInfer single-format paged KV (page 16): the prefix pages are referenced
                    by every request (no memory duplication), each request still reads them
  FI-flatdup-cc     same but the prefix pages are physically copied per request (isolates L2 reuse)
  FI-ML-{k}         FlashInfer MultiLevelCascadeAttentionWrapper with k levels (one batch-prefill
                    launch per level + merge_state_in_place per extra level)
  OURS-fused(M)     our composable-format plan: every *materialized* internal node v in M becomes one
                    "request" of a single multi-query batch-prefill launch whose queries are all
                    requests below v (rows gathered from q), every request's remaining KV
                    (non-materialized ancestors + suffix) is one flat decode launch over a page list
                    that simply concatenates the page ids (no data movement), and one Triton kernel
                    merges a variable number of attention states per request.
                    => 3-4 kernels independent of tree depth, FlashInfer's load balancer sees all
                       tree nodes of all levels at once, and M can be any subset of nodes
                       (chosen by the cost model in selector.py).
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import triton
import triton.language as tl

import flashinfer
from flash_attn import flash_attn_with_kvcache as fa2_kvcache

try:
    import flash_attn_interface as fa3
    HAS_FA3 = True
except Exception:  # noqa
    HAS_FA3 = False

from workload import PAGE, Workload

DEV = "cuda"
DT = torch.float16
D = 128
HQ = 32
WS_BYTES = 256 * 1024 * 1024

# ----------------------------------------------------------------------------- merge kernel
LSE_BASE2 = True  # set by probe_lse_base()


@triton.jit
def _merge_kernel(out_ptr, r_o_ptr, r_lse_ptr, p_o_ptr, p_lse_ptr, ptr_ptr, rows_ptr,
                  H: tl.constexpr, HD: tl.constexpr, BH: tl.constexpr, BASE2: tl.constexpr):
    """out[i] = R[i] (+) P[rows[ptr[i]:ptr[i+1]]]  for query row i, BH heads per program."""
    i = tl.program_id(0)
    hb = tl.program_id(1)
    offs_h = hb * BH + tl.arange(0, BH)
    offs_d = tl.arange(0, HD)
    off2 = offs_h[:, None] * HD + offs_d[None, :]
    acc = tl.load(r_o_ptr + i * H * HD + off2).to(tl.float32)
    m = tl.load(r_lse_ptr + i * H + offs_h)
    if not BASE2:
        m = m * 1.4426950408889634
    start = tl.load(ptr_ptr + i)
    end = tl.load(ptr_ptr + i + 1)
    for j in range(start, end):
        row = tl.load(rows_ptr + j).to(tl.int64)
        s2 = tl.load(p_lse_ptr + row * H + offs_h)
        if not BASE2:
            s2 = s2 * 1.4426950408889634
        o2 = tl.load(p_o_ptr + row * H * HD + off2).to(tl.float32)
        mx = tl.maximum(m, s2)
        w1 = tl.exp2(m - mx)
        w2 = tl.exp2(s2 - mx)
        acc = (acc * w1[:, None] + o2 * w2[:, None]) / (w1 + w2)[:, None]
        m = mx + tl.log2(w1 + w2)
    tl.store(out_ptr + i * H * HD + off2, acc.to(tl.float16))


@triton.jit
def _gather_kernel(dst_ptr, src_ptr, idx_ptr, ROW: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    src = tl.load(idx_ptr + i).to(tl.int64)
    offs = j * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + i.to(tl.int64) * ROW + offs, tl.load(src_ptr + src * ROW + offs))


def gather_rows(q, idx):
    """q[idx] for a [N, H, D] tensor (one program per row chunk; torch's index_select is slow for
    few long rows)."""
    n = idx.shape[0]
    row = q.shape[1] * q.shape[2]
    out = torch.empty((n,) + tuple(q.shape[1:]), dtype=q.dtype, device=q.device)
    BLOCK = 1024 if row % 1024 == 0 else row
    _gather_kernel[(n, row // BLOCK)](out, q, idx, ROW=row, BLOCK=BLOCK, num_warps=4)
    return out


def merge_varlen(r_o, r_lse, p_o, p_lse, ptr, rows, out=None):
    n, H, hd = r_o.shape
    if out is None:
        out = torch.empty_like(r_o)
    BH = 8 if H % 8 == 0 else 1
    _merge_kernel[(n, H // BH)](out, r_o, r_lse, p_o, p_lse, ptr, rows, H=H, HD=hd, BH=BH,
                                BASE2=LSE_BASE2, num_warps=4)
    return out


def probe_lse_base():
    """Find out whether FlashInfer returns log2- or ln-based LSE (needed by our merge kernel)."""
    global LSE_BASE2
    L, hk = 100, 8
    q = torch.randn(1, HQ, D, dtype=DT, device=DEV)
    kv = torch.randn(math.ceil(L / PAGE), 2, PAGE, hk, D, dtype=DT, device=DEV)
    ws = torch.empty(WS_BYTES // 8, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    npg = kv.shape[0]
    w.plan(torch.tensor([0, npg], dtype=torch.int32, device=DEV), torch.arange(npg, dtype=torch.int32, device=DEV),
           torch.tensor([L - (npg - 1) * PAGE], dtype=torch.int32, device=DEV), HQ, hk, D, PAGE,
           q_data_type=DT, kv_data_type=DT)
    _, lse = w.run(q, kv, return_lse=True)
    k = kv[:, 0].reshape(-1, hk, D)[:L].float().repeat_interleave(HQ // hk, 1)
    s = torch.einsum("hd,lhd->hl", q[0].float(), k) / math.sqrt(D)
    ln = torch.logsumexp(s, -1)
    e2 = (lse[0] - ln / math.log(2)).abs().max().item()
    ee = (lse[0] - ln).abs().max().item()
    LSE_BASE2 = e2 < ee
    return dict(lse_err_base2=e2, lse_err_ln=ee, base2=LSE_BASE2)


# ----------------------------------------------------------------------------- paged KV pool
class KVPool:
    """Unified paged KV pool for one workload: every internal node and every suffix owns its own
    pages (node lengths are page multiples). Page ids are randomly permuted (realistic allocation)."""

    def __init__(self, wl: Workload, hk: int, seed: int = 0):
        self.wl, self.hk = wl, hk
        g = torch.Generator(device="cpu").manual_seed(seed)
        node_np = [n.length // PAGE for n in wl.nodes]
        suf_np = [math.ceil(int(s) / PAGE) for s in wl.suffix_len]
        total = sum(node_np) + sum(suf_np)
        perm = torch.randperm(total, generator=g).numpy().astype(np.int32)
        p = 0
        self.node_pages, self.suf_pages = [], []
        for c in node_np:
            self.node_pages.append(perm[p:p + c]); p += c
        for c in suf_np:
            self.suf_pages.append(perm[p:p + c]); p += c
        self.suf_last = np.array([int(s) - (c - 1) * PAGE for s, c in zip(wl.suffix_len, suf_np)], np.int32)
        self.n_pages = total
        torch.manual_seed(seed)
        self.data = torch.randn(total, 2, PAGE, hk, D, dtype=DT, device=DEV)
        self.paths = [wl.path(r) for r in range(wl.bs)]

    def req_pages(self, r: int, skip=()) -> np.ndarray:
        parts = [self.node_pages[v] for v in self.paths[r] if v not in skip] + [self.suf_pages[r]]
        return np.concatenate(parts)

    def req_kv(self, r: int):
        """Contiguous K, V of request r: [L, hk, D] each."""
        pg = torch.from_numpy(self.req_pages(r).astype(np.int64)).to(DEV)
        kv = self.data[pg]                                  # [np, 2, PAGE, hk, D]
        L = int(self.wl.kv_len()[r]) if not hasattr(self, "_kvlen") else int(self._kvlen[r])
        k = kv[:, 0].reshape(-1, self.hk, D)[:L]
        v = kv[:, 1].reshape(-1, self.hk, D)[:L]
        return k, v

    def bytes_logical(self):
        return int(self.wl.kv_len().sum()) * 2 * self.hk * D * 2

    def bytes_distinct(self):
        return self.n_pages * PAGE * 2 * self.hk * D * 2


def _t(x, dtype=torch.int32):
    return torch.as_tensor(np.asarray(x), dtype=dtype).to(DEV)


def _host(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.int32)


# ----------------------------------------------------------------------------- reference
def reference(pool: KVPool, q: torch.Tensor, qo_indptr: np.ndarray, reqs: List[int]):
    """fp32 attention for the given requests. q: [sum(qo_len), HQ, D]. Returns {r: [qo, HQ, D]}.
    Causal for append (query token j of request r sees KV positions <= L - qo + j)."""
    out = {}
    pool._kvlen = pool.wl.kv_len()
    for r in reqs:
        k, v = pool.req_kv(r)
        g = HQ // pool.hk
        kk = k.float().repeat_interleave(g, 1)
        vv = v.float().repeat_interleave(g, 1)
        qq = q[qo_indptr[r]:qo_indptr[r + 1]].float()       # [qo, HQ, D]
        s = torch.einsum("qhd,lhd->hql", qq, kk) / math.sqrt(D)
        qo, L = qq.shape[0], kk.shape[0]
        if qo > 1:
            pos_q = torch.arange(L - qo, L, device=DEV)[:, None]
            mask = torch.arange(L, device=DEV)[None, :] > pos_q
            s = s.masked_fill(mask[None], float("-inf"))
        out[r] = torch.einsum("hql,lhd->qhd", s.softmax(-1), vv)
    return out


# ----------------------------------------------------------------------------- variant builders
class Variant:
    """name, run() -> output [sum(qo), HQ, D]; plan() re-plans (host overhead measurement)."""

    def __init__(self, name, run, plan=None, info=None):
        self.name, self.run, self.plan, self.info = name, run, plan, info or {}


def _flat_arrays(pool: KVPool, skip=()):
    pages = [pool.req_pages(r, skip) for r in range(pool.wl.bs)]
    indptr = np.concatenate([[0], np.cumsum([len(p) for p in pages])]).astype(np.int32)
    return indptr, np.concatenate(pages).astype(np.int32), pool.suf_last.copy()


def build_flat(pool: KVPool, q, kind="cc", data=None, arrays=None, name=None):
    wl, hk = pool.wl, pool.hk
    indptr, indices, last = arrays if arrays is not None else _flat_arrays(pool)
    data = pool.data if data is None else data
    ws = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
    decode = bool((wl.qo_len == 1).all())
    if decode:
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=(kind == "tc"))

        def plan():
            w.plan(_t(indptr), _t(indices), _t(last), HQ, hk, D, PAGE, q_data_type=DT, kv_data_type=DT)
    else:
        backend = {"cc": "fa2", "tc": "fa3"}.get(kind, kind)
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend=backend)
        qo_indptr = np.concatenate([[0], np.cumsum(wl.qo_len)]).astype(np.int32)

        def plan():
            w.plan(_t(qo_indptr), _t(indptr), _t(indices), _t(last), HQ, hk, D, PAGE, causal=True,
                   q_data_type=DT, kv_data_type=DT)
    plan()
    return Variant(name or f"FI-flat-{kind}", lambda: w.run(q, data), plan,
                   dict(launches=1, kv_pages_read=int(len(indices))))


def build_flat_dup(pool: KVPool, q, kind="cc", max_bytes=16e9):
    """Prefix pages physically duplicated for every request (no sharing at all)."""
    wl = pool.wl
    pages = [pool.req_pages(r) for r in range(wl.bs)]
    n = sum(len(p) for p in pages)
    if n * PAGE * 2 * pool.hk * D * 2 > max_bytes:
        return None
    src = torch.from_numpy(np.concatenate(pages).astype(np.int64)).to(DEV)
    dup = pool.data[src]                                   # contiguous copy, page i of the copy
    indptr = np.concatenate([[0], np.cumsum([len(p) for p in pages])]).astype(np.int32)
    perm = np.random.default_rng(1).permutation(n).astype(np.int32)  # shuffle like the shared pool
    dup2 = torch.empty_like(dup)
    dup2[torch.from_numpy(perm.astype(np.int64)).to(DEV)] = dup
    del dup
    v = build_flat(pool, q, kind, data=dup2, arrays=(indptr, perm, pool.suf_last.copy()),
                   name=f"FI-flatdup-{kind}")
    v.keep = dup2
    return v


def level_partition(pool: KVPool, n_levels: Optional[int] = None):
    """Levels for FlashInfer's MultiLevelCascadeAttentionWrapper.
    Level l (l < n_levels-1) holds, for every request, its ancestor at depth l; consecutive requests
    with the same ancestor form one segment (shared). If n_levels-1 < tree depth, the remaining
    ancestors are folded into the last (unique) level. Requests that have no ancestor at depth l get
    one page of their own KV (taken from the front of their remaining pages) so that every level
    partitions all queries, as the wrapper requires. Returns None if impossible."""
    wl = pool.wl
    depth = max([n.depth for n in wl.nodes], default=-1) + 1
    if n_levels is None:
        n_levels = depth + 1
    n_shared = n_levels - 1
    remaining = [list(pool.req_pages(r, skip={v for v in pool.paths[r] if wl.nodes[v].depth < n_shared}))
                 for r in range(wl.bs)]
    levels = []
    for l in range(n_shared):
        segs = []  # (lo, hi, pages, last)
        r = 0
        while r < wl.bs:
            anc = [v for v in pool.paths[r] if wl.nodes[v].depth == l]
            if anc:
                v = anc[0]
                nd = wl.nodes[v]
                segs.append((r, nd.hi, pool.node_pages[v], PAGE))
                r = nd.hi
            else:
                if len(remaining[r]) < 2:
                    return None
                segs.append((r, r + 1, np.array([remaining[r].pop(0)], np.int32), PAGE))
                r += 1
        levels.append(segs)
    segs = [(r, r + 1, np.array(remaining[r], np.int32), int(pool.suf_last[r])) for r in range(wl.bs)]
    levels.append(segs)
    return levels


def build_multilevel(pool: KVPool, q, n_levels=None, backend=None):
    """backend=None: the wrapper as shipped (each level is a BatchPrefillWithPagedKVCacheWrapper with
    backend='auto', which selects the FA3 template on H100). backend='fa2': same wrapper, FA2 template
    forced on every level (ablation)."""
    wl, hk = pool.wl, pool.hk
    levels = level_partition(pool, n_levels)
    if levels is None:
        return None
    qo_cum = np.concatenate([[0], np.cumsum(wl.qo_len)]).astype(np.int32)
    arrs = []
    for segs in levels:
        qo = np.array([qo_cum[s[0]] for s in segs] + [qo_cum[-1]], np.int32)
        kvp = np.concatenate([[0], np.cumsum([len(s[2]) for s in segs])]).astype(np.int32)
        idx = np.concatenate([s[2] for s in segs]).astype(np.int32)
        last = np.array([s[3] for s in segs], np.int32)
        arrs.append((qo, kvp, idx, last))
    ws = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
    w = flashinfer.MultiLevelCascadeAttentionWrapper(len(levels), ws, "NHD")
    if backend is not None:
        for pw in w._batch_prefill_wrappers:
            pw._backend = backend

    def plan():
        w.plan([_t(a[0]) for a in arrs], [_t(a[1]) for a in arrs], [_t(a[2]) for a in arrs],
               [_t(a[3]) for a in arrs], HQ, hk, D, PAGE, causal=bool((wl.qo_len > 1).any()), q_data_type=DT)
    plan()
    return Variant(f"FI-ML-{len(levels)}" + (f"-{backend}" if backend else ""), lambda: w.run(q, pool.data), plan,
                   dict(launches=len(levels), n_levels=len(levels)))


def fused_arrays(pool: KVPool, M: List[int]):
    """Host-side index construction for OURS-fused (pure numpy). Returns dict of arrays."""
    wl = pool.wl
    M = sorted(set(int(v) for v in M))
    Mset = set(M)
    qo_cum = np.concatenate([[0], np.cumsum(wl.qo_len)]).astype(np.int64)
    # shared launch: one segment per materialized node, queries = all tokens of requests below it
    gather, p_qo, p_kvp, p_idx = [], [0], [0], []
    row_of = {}  # (node, request) -> first P row of that request in the node's segment
    for v in M:
        nd = wl.nodes[v]
        a, b = qo_cum[nd.lo], qo_cum[nd.hi]
        base = p_qo[-1]
        for r in range(nd.lo, nd.hi):
            row_of[(v, r)] = base + (qo_cum[r] - a)
        gather.append(np.arange(a, b))
        p_qo.append(base + (b - a))
        p_idx.append(pool.node_pages[v])
        p_kvp.append(p_kvp[-1] + len(pool.node_pages[v]))
    # remainder launch (flat over non-materialized pages)
    r_indptr, r_idx, r_last = _flat_arrays(pool, skip=Mset)
    # merge CSR over query rows
    ptr, rows = [0], []
    for r in range(wl.bs):
        anc = [v for v in pool.paths[r] if v in Mset]
        for t in range(int(wl.qo_len[r])):
            rows.extend(row_of[(v, r)] + t for v in anc)
            ptr.append(len(rows))
    return dict(M=M, gather=np.concatenate(gather).astype(np.int64) if gather else np.zeros(0, np.int64),
                p_qo=np.array(p_qo, np.int32), p_kvp=np.array(p_kvp, np.int32),
                p_idx=np.concatenate(p_idx).astype(np.int32) if p_idx else np.zeros(0, np.int32),
                p_last=np.full(len(M), PAGE, np.int32),
                r_indptr=r_indptr, r_idx=r_idx, r_last=r_last,
                ptr=np.array(ptr, np.int32), rows=np.array(rows if rows else [0], np.int32))


def build_fused(pool: KVPool, q, M: List[int], p_backend="fa2", r_kind="cc", name=None):
    wl, hk = pool.wl, pool.hk
    if len(M) == 0:
        return build_flat(pool, q, r_kind, name=name or "OURS-fused(flat)")
    t0 = time.perf_counter()
    A = fused_arrays(pool, M)
    prep_us = (time.perf_counter() - t0) * 1e6
    decode = bool((wl.qo_len == 1).all())
    ws_p = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
    ws_r = torch.empty(WS_BYTES, dtype=torch.uint8, device=DEV)
    wp = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws_p, "NHD", backend=p_backend)
    if decode:
        wr = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws_r, "NHD", use_tensor_cores=(r_kind == "tc"))
    else:
        wr = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws_r, "NHD",
                                                            backend={"cc": "fa2", "tc": "fa3"}.get(r_kind, r_kind))
    qo_cum = np.concatenate([[0], np.cumsum(wl.qo_len)]).astype(np.int32)
    g = {}

    def plan():
        g["gather"] = torch.as_tensor(A["gather"]).to(DEV)
        g["ptr"], g["rows"] = _t(A["ptr"]), _t(A["rows"])
        wp.plan(_t(A["p_qo"]), _t(A["p_kvp"]), _t(A["p_idx"]), _t(A["p_last"]), HQ, hk, D, PAGE,
                causal=False, q_data_type=DT, kv_data_type=DT)
        if decode:
            wr.plan(_t(A["r_indptr"]), _t(A["r_idx"]), _t(A["r_last"]), HQ, hk, D, PAGE,
                    q_data_type=DT, kv_data_type=DT)
        else:
            wr.plan(_t(qo_cum), _t(A["r_indptr"]), _t(A["r_idx"]), _t(A["r_last"]), HQ, hk, D, PAGE,
                    causal=True, q_data_type=DT, kv_data_type=DT)
    plan()
    out_buf = torch.empty_like(q)

    identity = bool(len(A["gather"]) == q.shape[0] and (A["gather"] == np.arange(q.shape[0])).all())

    def run():
        qp = q if identity else gather_rows(q, g["gather"])
        po, plse = wp.run(qp, pool.data, return_lse=True)
        ro, rlse = wr.run(q, pool.data, return_lse=True)
        return merge_varlen(ro, rlse, po, plse, g["ptr"], g["rows"], out_buf)

    nm = name or f"OURS-fused-{p_backend}-{r_kind}"
    return Variant(nm, run, plan, dict(launches=4, n_mat=len(A["M"]), prep_us=prep_us,
                                        p_rows=int(A["p_qo"][-1]), p_pages=int(len(A["p_idx"])),
                                        r_pages=int(len(A["r_idx"])), n_states=int(len(A["rows"]))))


def build_fa(pool: KVPool, q, max_padded_bytes=16e9):
    """FA3 contiguous padded (prefix duplicated) and FA2 paged-256 with shared blocks. Decode only."""
    wl, hk = pool.wl, pool.hk
    out = []
    if not (wl.qo_len == 1).all():
        return out
    pool._kvlen = kvl = wl.kv_len()
    bs, maxL = wl.bs, int(kvl.max())
    q4 = q.unsqueeze(1)
    seqlens = _t(kvl)
    if HAS_FA3 and bs * maxL * hk * D * 4 <= max_padded_bytes:
        k_c = torch.zeros(bs, maxL, hk, D, dtype=DT, device=DEV)
        v_c = torch.zeros_like(k_c)
        for r in range(bs):
            k, v = pool.req_kv(r)
            k_c[r, :k.shape[0]] = k
            v_c[r, :v.shape[0]] = v
        vv = Variant("FA3-padded", lambda: fa3.flash_attn_with_kvcache(q4, k_c, v_c, cache_seqlens=seqlens),
                     None, dict(launches=1))
        vv.keep = (k_c, v_c)
        out.append(vv)
    # FA2 paged with 256-token blocks; a block is shared iff its token content source is identical
    B = 256
    blocks, table = {}, []
    for r in range(bs):
        segs = []  # list of (owner, start, end) token ranges in order
        for v in pool.paths[r]:
            segs.append((("n", v), 0, wl.nodes[v].length))
        segs.append((("s", r), 0, int(wl.suffix_len[r])))
        # flatten into token-source key per block
        toks, row = [], []
        for owner, s, e in segs:
            toks.append((owner, s, e))
        pos, keys, cur = 0, [], []
        for owner, s, e in toks:
            while s < e:
                take = min(e - s, B - (pos % B))
                cur.append((owner, s, s + take))
                s += take
                pos += take
                if pos % B == 0:
                    keys.append(tuple(cur)); cur = []
        if cur:
            keys.append(tuple(cur))
        for kk in keys:
            if kk not in blocks:
                blocks[kk] = len(blocks)
            row.append(blocks[kk])
        table.append(row)
    nb = len(blocks)
    if nb * B * hk * D * 4 > max_padded_bytes:
        return out
    k_p = torch.zeros(nb, B, hk, D, dtype=DT, device=DEV)
    v_p = torch.zeros_like(k_p)
    # fill blocks from the requests' contiguous KV
    filled = set()
    for r in range(bs):
        k, v = pool.req_kv(r)
        for j, b in enumerate(table[r]):
            if b in filled:
                continue
            s, e = j * B, min(k.shape[0], (j + 1) * B)
            k_p[b, :e - s] = k[s:e]
            v_p[b, :e - s] = v[s:e]
            filled.add(b)
    maxb = max(len(t) for t in table)
    bt = torch.zeros(bs, maxb, dtype=torch.int32, device=DEV)
    for r, t in enumerate(table):
        bt[r, :len(t)] = _t(t)
    vv = Variant("FA2-paged", lambda: fa2_kvcache(q4, k_p, v_p, cache_seqlens=seqlens, block_table=bt),
                 None, dict(launches=1, fa2_blocks=nb))
    vv.keep = (k_p, v_p, bt)
    out.append(vv)
    return out
