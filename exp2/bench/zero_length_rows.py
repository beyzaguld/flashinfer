import argparse

import numpy as np
import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper

HEADS, KV_HEADS, DIM, TOKENS = 32, 8, 128, 100_000


def offsets(lengths):
    return torch.tensor(np.r_[0, np.cumsum(lengths)], dtype=torch.int32)


def attend(backend, workspace, q, k, v, new_tokens, kv_lengths, pages):
    wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend=backend)
    wrapper.plan(
        offsets([new_tokens] * len(kv_lengths)), offsets(kv_lengths), pages,
        torch.ones(len(kv_lengths), dtype=torch.int32), HEADS, KV_HEADS, DIM, 1,
        causal=False, q_data_type=q.dtype, kv_data_type=k.dtype,
    )
    return wrapper.run(q, (k, v), return_lse=True)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-lengths", default="0,700")
    parser.add_argument("--new-tokens", type=int, default=400)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    kv_lengths = [int(x) for x in args.kv_lengths.split(",")]
    k, v = (torch.randn(TOKENS, KV_HEADS, DIM, dtype=torch.float16, device="cuda") for _ in range(2))
    workspace = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")
    empty = torch.repeat_interleave(torch.tensor(kv_lengths) == 0, args.new_tokens).cuda()
    wrong = {"fa2": 0, "fa3": 0}
    difference = 0.0
    for _ in range(args.iterations):
        q = torch.randn(len(empty), HEADS, DIM, dtype=torch.float16, device="cuda")
        pages = torch.randint(0, TOKENS, (max(1, sum(kv_lengths)),), dtype=torch.int32, device="cuda")
        outputs = {b: attend(b, workspace, q, k, v, args.new_tokens, kv_lengths, pages) for b in wrong}
        for backend, output in outputs.items():
            wrong[backend] += bool((output[empty] != 0).any())
        if (~empty).any():
            gap = (outputs["fa3"][~empty].float() - outputs["fa2"][~empty].float()).abs().max()
            difference = max(difference, float(gap))
    print(f"kv_lengths={args.kv_lengths} iterations={args.iterations} seed={args.seed}")
    for backend, count in wrong.items():
        print(f"{backend}: iterations with non-zero output in rows without KV tokens: {count}")
    print(f"largest fa2/fa3 difference in the other rows: {difference:.1e}")
