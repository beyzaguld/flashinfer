import numpy as np
import torch
from flashinfer import (
    BatchPrefillWithPagedKVCacheWrapper,
    BatchPrefillWithRaggedKVCacheWrapper,
    merge_state,
)

from sglang.srt.layers.attention.one_launch import EMPTY_LSE, OneLaunch, saves_reads
from sglang.srt.mem_cache.tree_plan import JOINT_TOKENS

FA3_TOKENS = 256
INDEX_PADDING = 128
UNSHARED_TILE, SHARED_TILE, JOINT_TILE = 16, 64, 128


def _indptr(lens):
    out = np.zeros(len(lens) + 1, np.int32)
    np.cumsum(lens, out=out[1:])
    return torch.from_numpy(out)


class TreeExtend:
    def __init__(
        self,
        module,
        num_heads,
        num_kv_heads,
        head_dim,
        dtype,
        kv_dtype,
        req_to_token,
        wrapper_buffer,
        workspace,
    ):
        self.shape = (num_heads, num_kv_heads, head_dim)
        self.req_to_token, self.device = req_to_token, req_to_token.device
        self.dtype, self.kv_dtype = dtype, kv_dtype
        self.causal = BatchPrefillWithRaggedKVCacheWrapper(wrapper_buffer, "NHD")
        self.context = {
            backend: BatchPrefillWithPagedKVCacheWrapper(wrapper_buffer, "NHD", backend=backend)
            for backend in ("fa2", "fa3")
        }
        self.kv_tile = 32 if head_dim == 256 else 96
        self.shared_rows = SHARED_TILE // (num_heads // num_kv_heads)
        self.joint_tile = SHARED_TILE if head_dim == 256 else JOINT_TILE
        self.zeros = torch.zeros(INDEX_PADDING, dtype=torch.int32, device=self.device)
        rows = req_to_token.size(0) + JOINT_TOKENS
        self.launches = {
            tile: OneLaunch(
                module, rows, *self.shape, req_to_token, workspace, tile, 2 * rows, eager=True
            )
            for tile in {UNSHARED_TILE, SHARED_TILE, self.joint_tile}
        }

    def plan(self, info):
        n = info.num_append
        prefix, new, slots = info.prefix[:n], info.new[:n], info.slots[:n].tolist()
        self.appended, self.joint = info.appended, info.joint
        self.launch = self.paged = self.empty = self.gather = None
        q_indptr = _indptr(new)
        fa3 = (
            not info.joint
            and info.appended > FA3_TOKENS
            and self.kv_dtype == self.dtype
            and prefix.any()
        )
        head = prefix // self.kv_tile * self.kv_tile if fa3 else prefix
        self.causal.plan(
            q_indptr, _indptr(prefix - head + new), *self.shape, causal=True, q_data_type=self.dtype
        )
        if fa3:
            spans = zip(slots, head.tolist(), (prefix + new).tolist())
            self.gather = torch.cat([self.req_to_token[s, a:b] for s, a, b in spans])
        if not info.joint and head.any():
            self._plan_context("fa3" if fa3 else "fa2", q_indptr, slots, head, new)
        if info.num_decode:
            self._plan_launch(info)

    def _plan_context(self, backend, q_indptr, slots, head, new):
        pages = [
            self.req_to_token[slot, :length] if length else self.zeros[: self.kv_tile]
            for slot, length in zip(slots, head.tolist())
        ]
        empty = np.flatnonzero(np.repeat(head == 0, new))
        if len(empty):
            self.empty = torch.from_numpy(empty).to(self.device, non_blocking=True)
        self.paged = self.context[backend]
        self.paged.plan(
            q_indptr,
            _indptr(np.where(head, head, self.kv_tile)),
            torch.cat([*pages, self.zeros]),
            torch.ones(len(slots), dtype=torch.int32),
            *self.shape,
            1,
            causal=False,
            q_data_type=self.dtype,
            kv_data_type=self.kv_dtype,
        )

    def _plan_launch(self, info):
        order, nodes = info.plan.order, info.plan.nodes
        new = info.new[info.first_row :]
        is_decode = order + info.first_row >= info.num_append
        context = info.prefix[info.first_row :][order] + is_decode
        count = new[order]
        start = np.zeros(len(order) + 1, np.int64)
        np.cumsum(count, out=start[1:])
        shared = np.zeros(len(order), np.int64)
        for first, last, _, end in nodes:
            shared[first:last] = end
        own = np.flatnonzero((count > 1) & (context > shared))
        tree_rows = [start[nodes[:, 0]], start[nodes[:, 1]], nodes[:, 2], nodes[:, 3]]
        own_rows = [start[own], start[own + 1], shared[own], context[own]]
        rows = np.concatenate([np.stack(tree_rows, 1), np.stack(own_rows, 1)])

        if info.joint:
            tile = self.joint_tile
        elif saves_reads(nodes, context.sum(), self.shared_rows):
            tile = SHARED_TILE
        else:
            tile = UNSHARED_TILE
        self.launch = self.launches[tile]
        row_start = info.slots[info.first_row :][order] * self.req_to_token.size(1)
        self.launch.plan(rows, np.repeat(context, count), np.repeat(row_start, count))

        source = np.cumsum(new) - new
        self._set_order(np.repeat(source[order] - start[:-1], count) + np.arange(start[-1]))

    def _set_order(self, perm):
        self.perm = None
        if (perm != np.arange(len(perm))).any():
            index = torch.from_numpy(np.stack([perm, np.argsort(perm)]))
            self.perm, self.inverse = index.to(self.device, non_blocking=True)

    def plan_decode(self, info):
        order, nodes = info.plan.order, info.plan.nodes
        self.launch = self.launches[SHARED_TILE]
        row_start = info.slots[order] * self.req_to_token.size(1)
        self.launch.plan(nodes, info.lens[order], row_start)
        self._set_order(order)

    def run_decode(self, q, kv):
        return self._run_launch(q, kv)[0]

    def _run_launch(self, q, kv, lse=None):
        if self.perm is None:
            return self.launch.run(q, kv, lse), lse
        out = self.launch.run(q[self.perm], kv, lse)
        return out[self.inverse], None if lse is None else lse[self.inverse]

    def run(self, q, k, v, kv):
        n = self.appended
        k, v = (k[:n], v[:n]) if self.gather is None else (x[self.gather] for x in kv)
        out, lse = self.causal.run(q[:n], k, v, return_lse=True)
        if self.joint:
            context_lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
            context, context_lse = self._run_launch(q, kv, context_lse)
            out, _ = merge_state(out, lse, context[:n], context_lse[:n])
            return torch.cat([out, context[n:]])
        if self.paged is not None:
            context, context_lse = self.paged.run(q[:n], kv, return_lse=True)
            if self.empty is not None:
                context_lse.index_fill_(0, self.empty, EMPTY_LSE)
            out, _ = merge_state(out, lse, context, context_lse)
        if self.launch is not None:
            out = torch.cat([out, self._run_launch(q[n:], kv)[0]])
        return out
