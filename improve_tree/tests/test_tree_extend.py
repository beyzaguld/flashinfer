import argparse
import collections

import numpy as np
import torch

from sglang.srt import flashinfer_direct
from flashinfer.prefill import get_batch_prefill_module
from sglang.srt.layers.attention.one_launch import LaunchWorkspace
from sglang.srt.layers.attention.tree_extend import TreeExtend
from sglang.srt.mem_cache.tree_plan import ExtendInfo

WIDTH, SLOTS = 1 << 15, 256
DTYPE, DEVICE, TOLERANCE = torch.float16, "cuda", 2e-2


class Node:
    def __init__(self, parent, value):
        self.parent, self.key, self.value = parent, value, value


class Request:
    def __init__(self, node):
        self.last_node = node

    def cached(self):
        path, node = [np.zeros(0, np.int64)], self.last_node
        while node.parent is not None:
            path.insert(1, node.value)
            node = node.parent
        return np.concatenate(path)


class Pages:
    def __init__(self):
        self.used = 0

    def take(self, count):
        self.used += count
        return np.arange(self.used - count, self.used)


def random_batch(rng):
    pages, root = Pages(), Node(None, [])
    nodes = [Node(root, pages.take(rng.integers(1, 3000))) for _ in range(rng.integers(1, 4))]
    for _ in range(rng.integers(0, 4)):
        nodes.append(Node(nodes[rng.integers(len(nodes))], pages.take(rng.integers(1, 1500))))
    short = [Node(root, pages.take(rng.integers(1, 8))) for _ in range(2)]
    num_append, num_decode = int(rng.integers(1, 5)), int(rng.integers(0, 70))
    longest = 60 if rng.random() < 0.5 else 700
    requests, prefix, new, tokens = [], [], [], []
    for i in range(num_append + num_decode):
        appending, draw = i < num_append, rng.random()
        if draw < (0.25 if appending else 0.1):
            node = root
        elif appending and draw < 0.4:
            node = short[rng.integers(2)]
        else:
            node = nodes[rng.integers(len(nodes))]
        request = Request(node)
        context = request.cached()
        if not appending:
            context = np.r_[context, pages.take(rng.integers(0, 800))]
        count = int(rng.integers(2, longest)) if appending else 1
        requests.append(request)
        prefix.append(len(context))
        new.append(count)
        tokens.append(np.r_[context, pages.take(count)])
    return requests, prefix, new, tokens, num_decode


def reference(q, keys, values):
    groups = q.size(0) // keys.size(1)
    keys = keys.float().repeat_interleave(groups, 1)
    values = values.float().repeat_interleave(groups, 1)
    scores = torch.einsum("hd,nhd->hn", q.float(), keys) / q.size(1) ** 0.5
    return torch.einsum("hn,nhd->hd", scores.softmax(-1), values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    args = parser.parse_args()
    heads, kv_heads, dim = args.heads, args.kv_heads, args.head_dim
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    keys, values = (torch.randn(400_000, kv_heads, dim, dtype=DTYPE, device=DEVICE) for _ in range(2))
    table = torch.zeros(SLOTS, WIDTH, dtype=torch.int32, device=DEVICE)
    module = get_batch_prefill_module(DTYPE, DTYPE, DTYPE, torch.int32, dim, 0, False, False, False)
    wrapper_buffer = torch.empty(384 * 2**20, dtype=torch.uint8, device=DEVICE)
    workspace = LaunchWorkspace(128 * 2**20, DEVICE)
    extend = TreeExtend(module, heads, kv_heads, dim, DTYPE, DTYPE, table, wrapper_buffer, workspace)
    worst = collections.defaultdict(float)
    for _ in range(args.cases):
        requests, prefix, new, tokens, num_decode = random_batch(rng)
        slots = rng.permutation(SLOTS)[: len(requests)]
        for slot, row in zip(slots.tolist(), tokens):
            table[slot, : len(row)] = torch.as_tensor(row, dtype=torch.int32, device=DEVICE)
        info = ExtendInfo(requests, prefix, new, slots, num_decode)
        extend.plan(info)
        q = torch.randn(sum(new), heads, dim, dtype=DTYPE, device=DEVICE)
        index = np.concatenate([row[-count:] for row, count in zip(tokens, new)])
        index = torch.as_tensor(index, device=DEVICE)
        out = extend.run(q, keys[index], values[index], (keys, values))
        first = 0
        for i, (row, count) in enumerate(zip(tokens, new)):
            kind = "decode" if i >= info.num_append else "append" if prefix[i] else "append, nothing cached"
            for j in {0, count - 1, int(rng.integers(count))}:
                seen = torch.as_tensor(row[: len(row) - count + j + 1], device=DEVICE)
                error = out[first + j].float() - reference(q[first + j], keys[seen], values[seen])
                worst[kind] = max(worst[kind], float(error.abs().max().nan_to_num(float("inf"))))
            first += count
    for kind, error in sorted(worst.items()):
        print(f"{kind}: largest error {error:.2e}")
    assert max(worst.values()) < TOLERANCE


if __name__ == "__main__":
    main()
