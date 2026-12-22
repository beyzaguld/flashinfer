import ctypes
import os

import numpy as np
import torch

MAX_CHUNK = 1 << 17
MAX_PARTIAL_ROWS = 1 << 20
EMPTY_LSE = -1e30
MIN_SAVED_TOKENS = 64
REPLAN_STEPS = 32
MAX_READ_SHARE = 0.4
SMALL_WORK, SMALL_CHUNK = 512, 256

_planner = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "tree_planner.so"))


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def _saved_tokens(nodes, tile_rows):
    rows = nodes[:, 1] - nodes[:, 0]
    tiles = -(-rows // tile_rows)
    return (rows - tiles) * (nodes[:, 3] - nodes[:, 2]).astype(np.int64)


def saves_reads(nodes, num_tokens, tile_rows):
    reads = num_tokens - _saved_tokens(nodes, tile_rows).sum()
    return bool(reads <= MAX_READ_SHARE * num_tokens)


def _merge_cheapest(nodes, num_rows, tile_rows):
    count, nodes = len(nodes), nodes.copy()
    parent, top = np.empty(count, np.int64), np.full(num_rows, -1)
    for i, (first, last) in enumerate(nodes[:, :2]):
        parent[i] = top[first]
        top[first:last] = i
    rows = nodes[:, 1] - nodes[:, 0]
    tiles, inner = -(-rows // tile_rows), parent >= 0
    children = np.bincount(parent[inner], (tiles - rows)[inner], count)
    cost = (nodes[:, 3] - nodes[:, 2]) * (rows - tiles + children)
    kept, removed = np.zeros(count, bool), np.zeros(count, bool)
    for i in np.argsort(cost, kind="stable"):
        if kept[i] or (inner[i] and removed[parent[i]]):
            continue
        removed[i] = True
        if inner[i]:
            kept[parent[i]] = True
        if 3 * removed.sum() >= count:
            break
    lifted = inner & removed[parent]
    nodes[lifted, 2] = nodes[parent[lifted], 2]
    return nodes[~removed]


class LaunchWorkspace:
    def __init__(self, num_bytes, device):
        self.buffer = torch.zeros(num_bytes, dtype=torch.uint8, device=device)
        self.device = self.buffer.device
        self.owner = None


class OneLaunch:
    def __init__(
        self,
        module,
        num_rows,
        num_heads,
        num_kv_heads,
        head_dim,
        req_to_token,
        workspace,
        tile,
        max_items=None,
        eager=False,
    ):
        self.module, self.workspace, self.eager = module, workspace, eager
        self.num_rows, self.num_heads, self.head_dim = num_rows, num_heads, head_dim
        self.pages = req_to_token.view(-1)
        self.tile_rows = tile // (num_heads // num_kv_heads)
        device = workspace.device
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.wave = 2 * num_sms // num_kv_heads
        items = max_items or max(3 * self.wave, 2 * num_rows + 2 * self.wave)
        row_bytes = num_heads * (2 * head_dim + 4)
        self.max_items = items
        self.max_partial = min(workspace.buffer.numel() // row_bytes, MAX_PARTIAL_ROWS)

        fields = {
            "kv_bounds": 2 * items + 1,
            "request": items,
            "last_q_tile": items,
            "last_kv_tile": items,
            "output": 2 * items + 1,
            "chunk": 1,
            "rows": 1,
            "merge": num_rows + 1,
            "q_bounds": 2 * items + 1,
            "valid": items,
        }
        offset, size = {}, 0
        for name, length in fields.items():
            offset[name] = size
            size += (length * (1 if name == "valid" else 4) + 15) // 16 * 16
        self.host = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
        self.plan_buffer = torch.zeros(size, dtype=torch.uint8, device=device)

        raw = self.host.numpy()
        view = {
            name: raw[offset[name] : offset[name] + 4 * length].view(np.int32)
            for name, length in fields.items()
            if name != "valid"
        }
        self.kv_bounds, self.q_bounds = view["kv_bounds"], view["q_bounds"]
        self.last_kv_tile, self.output = view["last_kv_tile"], view["output"]
        self.merge, self.rows = view["merge"], view["rows"]
        self.valid = raw[offset["valid"] : offset["valid"] + items]
        view["request"][:] = 2 * np.arange(items)
        view["chunk"][0], self.rows[0] = MAX_CHUNK, num_rows
        self.kv_bounds[-1] = self.pages.numel()

        self.bounds_bytes = 4 * (2 * items + 1)
        self.kv_indptr, self.q_indptr = (
            self.plan_buffer[offset[name] : offset[name] + self.bounds_bytes].view(torch.int32)
            for name in ("kv_bounds", "q_bounds")
        )
        self.last_page_len = torch.ones(2 * items, dtype=torch.int32, device=device)
        lse_offset = self.max_partial * num_heads * head_dim * 2 // 16 * 16
        lse_bytes = self.max_partial * num_heads * 4
        self.partial_lse = workspace.buffer[lse_offset : lse_offset + lse_bytes].view(torch.float32)
        self.last_item = np.zeros(num_rows, np.int32)
        self.num_partial = ctypes.c_int(0)
        self.plan_info = [
            items,
            num_rows,
            offset["rows"],
            tile,
            offset["request"],
            offset["last_q_tile"],
            offset["last_kv_tile"],
            offset["merge"],
            offset["output"],
            offset["chunk"],
            0,
            lse_offset,
            offset["valid"],
            1,
            1,
        ]
        self.plan_buffer.copy_(self.host)
        self.uid, self.age, self.lens = -1, 0, None

    def plan(self, nodes, lens, row_start):
        lens = np.ascontiguousarray(lens, np.int32)
        row_start = np.ascontiguousarray(row_start, np.int64)
        assert len(lens) <= self.num_rows
        nodes = np.asarray(nodes, np.int32).reshape(-1, 4)
        nodes = nodes[_saved_tokens(nodes, self.tile_rows) >= MIN_SAVED_TOKENS]
        total = int(lens.sum())
        while True:
            work = total - int(_saved_tokens(nodes, self.tile_rows).sum())
            items = self._fit(nodes, lens, row_start, work / self.wave)
            if items >= 0:
                break
            if not len(nodes):
                raise RuntimeError(f"{len(lens)} rows do not fit {self.max_items} work items")
            nodes = _merge_cheapest(nodes, len(lens), self.tile_rows)
        if self.eager:
            self.plan_info[0], self.plan_info[1], self.rows[0] = items, len(lens), len(lens)
        self.plan_buffer.copy_(self.host, non_blocking=True)
        partial = self.num_partial.value * self.num_heads
        self.workspace.buffer[: partial * self.head_dim * 2].zero_()
        self.partial_lse[:partial].fill_(EMPTY_LSE)

    def _fit(self, nodes, lens, row_start, wave_tokens):
        if wave_tokens < SMALL_WORK:
            chunk = max(SMALL_CHUNK, wave_tokens)
        else:
            chunk = max(SMALL_WORK, wave_tokens / 2)
        limit = min(MAX_CHUNK - REPLAN_STEPS, int(lens.max()))
        chunk = int(min(MAX_CHUNK - REPLAN_STEPS, chunk))
        first, last, start, end = (np.ascontiguousarray(nodes[:, k]) for k in range(4))

        def build(chunk):
            return _planner.tree_plan(
                len(lens),
                len(nodes),
                *map(_pointer, (first, last, start, end, lens, row_start)),
                self.tile_rows,
                chunk,
                MAX_CHUNK,
                self.max_items,
                self.max_partial,
                *map(_pointer, (self.last_kv_tile, self.q_bounds, self.kv_bounds)),
                *map(_pointer, (self.output, self.merge, self.valid, self.last_item)),
                ctypes.byref(self.num_partial),
            )

        items = build(chunk)
        if items < 0 and (chunk >= limit or build(limit) < 0):
            return -1
        while items < 0:
            chunk = min(limit, chunk * 5 // 4 + 1)
            items = build(chunk)
        return items

    def step(self, plan, lens, row_start):
        grown = (
            self.workspace.owner is self
            and self.uid == plan.uid
            and self.age < REPLAN_STEPS
            and np.array_equal(lens, self.lens + 1)
        )
        if grown:
            self.kv_bounds[2 * self.last_item[: plan.bs] + 1] += 1
            size = self.bounds_bytes
            self.plan_buffer[:size].copy_(self.host[:size], non_blocking=True)
            self.age += 1
        else:
            padded_lens = np.ones(self.num_rows, np.int32)
            padded_start = np.zeros(self.num_rows, np.int64)
            padded_lens[: plan.bs], padded_start[: plan.bs] = lens, row_start
            self.plan(plan.nodes, padded_lens, padded_start)
            self.workspace.owner, self.uid, self.age = self, plan.uid, 0
        self.lens = np.array(lens)

    def run(self, q, kv, lse=None):
        k, v = (x.unsqueeze(1) if x.dim() == 3 else x for x in kv)
        return self.module.paged_run(
            0,
            self.workspace.buffer,
            self.plan_buffer,
            self.plan_info,
            q,
            k,
            v,
            None,
            None,
            self.q_indptr,
            self.kv_indptr,
            self.pages,
            self.last_page_len,
            None,
            0,
            -1,
            0.0,
            self.head_dim**-0.5,
            1.0,
            1e4,
            lse,
        )
