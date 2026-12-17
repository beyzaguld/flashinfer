"""Reproduce the SGLang-0.3.4 'prefill with short cached prefix' call pattern on FlashInfer 0.2.0.post1:
BatchPrefillWithPagedKVCacheWrapper, page_size=1, NHD, tuple (k,v) 3-D buffers of a large token pool,
qo_len 50..1500 new tokens, kv_len = cached prefix 1..8 tokens, causal=False, forward_return_lse.
Compares backend='fa3' (what 'auto' picks on H100) with 'fa2' and with a torch reference."""
import sys, torch, flashinfer
torch.manual_seed(0)
POISON = len(sys.argv) > 2 and sys.argv[2] == "poison"
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else ["fa2", "fa3"]
dev = "cuda"; H, KVH, D = 32, 8, 128
POOL = 328846  # max_total_num_tokens of our SGLang server
k_buf = torch.randn(POOL + 1, KVH, D, dtype=torch.half, device=dev)
v_buf = torch.randn(POOL + 1, KVH, D, dtype=torch.half, device=dev)
ws = torch.empty(384 * 1024 * 1024, dtype=torch.uint8, device=dev)
wrappers = {b: flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend=b) for b in ONLY}
iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
maxdiff = {b: 0.0 for b in ONLY}
for it in range(iters):
    bs = int(torch.randint(1, 4, (1,)))
    qo = torch.randint(50, 1500, (bs,), dtype=torch.int32)
    kv = torch.randint(1, 9, (bs,), dtype=torch.int32)
    qo_indptr = torch.zeros(bs + 1, dtype=torch.int32); qo_indptr[1:] = torch.cumsum(qo, 0)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32); kv_indptr[1:] = torch.cumsum(kv, 0)
    kv_indices = torch.randperm(POOL, dtype=torch.int32)[: int(kv_indptr[-1])] + 1
    if POISON:  # place indices at the start of a buffer whose tail holds huge (invalid) token ids:
        # a kernel that reads kv_indices past kv_indptr[-1] and uses them would access memory far outside k_buf
        pb = torch.full((kv_indices.numel() + 65536,), 2**30, dtype=torch.int32, device=dev)
        pb[: kv_indices.numel()] = kv_indices.to(dev); kv_indices = pb[: kv_indices.numel()]
    last = torch.ones(bs, dtype=torch.int32)
    q = torch.randn(int(qo_indptr[-1]), H, D, dtype=torch.half, device=dev)
    outs = {}
    for b, w in wrappers.items():
        w.plan(qo_indptr.to(dev), kv_indptr.to(dev), kv_indices.to(dev), last.to(dev), H, KVH, D, 1)
        o, s = w.forward_return_lse(q, (k_buf, v_buf), causal=False, sm_scale=D ** -0.5)
        outs[b] = o
    torch.cuda.synchronize()
    # reference
    ref = []
    for i in range(bs):
        idx = kv_indices[kv_indptr[i]:kv_indptr[i + 1]].long().to(dev)
        kk = k_buf[idx].float().repeat_interleave(H // KVH, 1); vv = v_buf[idx].float().repeat_interleave(H // KVH, 1)
        qq = q[qo_indptr[i]:qo_indptr[i + 1]].float()
        p = torch.einsum("qhd,khd->hqk", qq, kk) * D ** -0.5
        ref.append(torch.einsum("hqk,khd->qhd", p.softmax(-1), vv))
    ref = torch.cat(ref)
    for b in outs:
        maxdiff[b] = max(maxdiff[b], (outs[b].float() - ref).abs().max().item())
    if it % 50 == 0: print(it, maxdiff, flush=True)
print("FINAL max abs diff vs fp32 reference:", maxdiff)
