import argparse

import numpy as np
import torch

from sglang.srt import flashinfer_direct
from flashinfer.prefill import get_batch_prefill_module
from sglang.srt.layers.attention.one_launch import LaunchWorkspace, OneLaunch
from sglang.srt.layers.attention.tree_extend import TreeExtend
from sglang.srt.mem_cache.tree_plan import DecodeInfo, TreePlan

WIDTH = 1 << 15
DTYPE, DEVICE, TOLERANCE = torch.float16, "cuda", 2e-2


class Node:
    def __init__(self, parent, length):
        self.parent, self.key = parent, range(length)


class Request:
    def __init__(self, node):
        self.last_node = node


def depth(node):
    length = 0
    while node.parent is not None:
        length, node = length + len(node.key), node.parent
    return length


def random_batch(rng, size):
    root = Node(None, 0)
    kind = rng.integers(3)
    if kind == 0:
        nodes, node = [], root
        for _ in range(size):
            node = Node(node, int(rng.integers(20, 400)))
            nodes.append(node)
    else:
        nodes = [root]
        for _ in range(int(rng.integers(1, 4 if kind == 1 else 40))):
            nodes.append(Node(nodes[rng.integers(len(nodes))], int(rng.integers(1, 1500))))
    picks = [nodes[i % len(nodes)] if kind == 0 else nodes[rng.integers(len(nodes))] for i in range(size)]
    lens = np.array([depth(node) + int(rng.integers(1, 700)) for node in picks])
    return [Request(node) for node in picks], lens


def fill_table(table, requests, lens, pool, rng):
    pages, first, used = rng.permutation(pool), {}, 0
    for slot, (request, length) in enumerate(zip(requests, lens)):
        path, node = [], request.last_node
        while node.parent is not None:
            path.append(node)
            node = node.parent
        row = []
        for node in reversed(path):
            if id(node) not in first:
                first[id(node)] = used
                used += len(node.key)
            row.append(np.arange(first[id(node)], first[id(node)] + len(node.key)))
        own = length - sum(map(len, row))
        row.append(np.arange(used, used + own))
        used += own
        table[slot, :length] = torch.from_numpy(pages[np.concatenate(row)]).int()


def reference(q, keys, values):
    groups = q.size(0) // keys.size(1)
    keys = keys.float().repeat_interleave(groups, 1)
    values = values.float().repeat_interleave(groups, 1)
    scores = torch.einsum("hd,nhd->hn", q.float(), keys) / q.size(1) ** 0.5
    return torch.einsum("hn,nhd->hd", scores.softmax(-1), values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    args = parser.parse_args()
    heads, kv_heads, dim = args.heads, args.kv_heads, args.head_dim
    rng, pool = np.random.default_rng(args.seed), 400_000
    torch.manual_seed(args.seed)
    keys, values = (torch.randn(pool, kv_heads, dim, dtype=DTYPE, device=DEVICE) for _ in range(2))
    table = torch.zeros(161, WIDTH, dtype=torch.int32, device=DEVICE)
    module = get_batch_prefill_module(DTYPE, DTYPE, DTYPE, torch.int32, dim, 0, False, False, False)
    workspace = LaunchWorkspace(128 * 2**20, DEVICE)
    wrapper_buffer = torch.empty(384 * 2**20, dtype=torch.uint8, device=DEVICE)
    direct = TreeExtend(module, heads, kv_heads, dim, DTYPE, DTYPE, table, wrapper_buffer, workspace)
    worst = 0.0
    for _ in range(args.cases):
        size = int(rng.integers(1, 161))
        requests, lens = random_batch(rng, size)
        lens = np.minimum(lens, WIDTH - 64)
        if any(depth(r.last_node) >= n for r, n in zip(requests, lens)):
            continue
        fill_table(table, requests, lens + 40, pool, rng)
        plan = TreePlan(requests)
        tile = 64 if len(plan.nodes) else 16
        launch = OneLaunch(module, size + 3, heads, kv_heads, dim, table, workspace, tile)
        workspace.buffer.view(torch.float16).fill_(float("nan"))
        for step in range(36):
            now = lens[plan.order] + step
            launch.step(plan, now, plan.order * WIDTH)
            if step not in (0, 1, 31, 33, 35):
                continue
            q = torch.randn(size + 3, heads, dim, dtype=DTYPE, device=DEVICE)
            out = launch.run(q, (keys, values))
            if step == 35:
                direct.plan_decode(DecodeInfo(plan, now[np.argsort(plan.order)], np.arange(size)))
                source = torch.from_numpy(np.argsort(plan.order)).to(DEVICE)
                error = direct.run_decode(q[source], (keys, values)).float() - out[source].float()
                worst = max(worst, float(error.abs().max().nan_to_num(float("inf"))))
            for row in rng.integers(size, size=6):
                index = table[int(plan.order[row]), : int(now[row])].long()
                error = out[row].float() - reference(q[row], keys[index], values[index])
                worst = max(worst, float(error.abs().max().nan_to_num(float("inf"))))
    print(f"largest error {worst:.2e}")
    assert worst < TOLERANCE


if __name__ == "__main__":
    main()
