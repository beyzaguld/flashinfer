"""
Agent-style shared-prefix workload generator (pure Python / numpy, no torch).

A batch is a *prefix forest*: internal nodes are shared KV segments (system prompt + tool
descriptions, per-agent / per-task context, branch points for parallel tool calls or
tree-of-thought), and every request (= one sequence being decoded / appended) hangs below
one internal node and owns a unique suffix (its multi-turn history tail + generated tokens).

The KV cache of request r is   concat(node KV along the root->parent path) + suffix KV.

Requests are numbered in DFS order, so the requests below any node form a contiguous range
[lo, hi). That is what FlashInfer's cascade (qo_indptr per level) and our fused cascade need.

Generators
  * regular_tree(...)  - controlled grid: per-level lengths and fan-outs (depth, branching),
                         shared/unique ratio, unique-length skew
  * agent_trace(...)   - randomized, irregular "realistic" agent batches (held-out evaluation)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

PAGE = 16  # tokens per KV page (shared node lengths are rounded to multiples of this)


@dataclass
class Node:
    id: int
    parent: int          # -1 for a root
    depth: int           # 0 for roots
    length: int          # tokens owned by this node (multiple of PAGE, > 0)
    lo: int = 0          # requests below this node: [lo, hi)
    hi: int = 0


@dataclass
class Workload:
    nodes: List[Node]
    req_node: np.ndarray          # deepest internal node of each request (-1: no shared prefix)
    suffix_len: np.ndarray        # unique tokens per request (>= 1)
    qo_len: np.ndarray            # query tokens per request (1 = decode)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ derived quantities
    @property
    def bs(self) -> int:
        return len(self.suffix_len)

    def path(self, r: int) -> List[int]:
        """Internal-node ids on the root->leaf path of request r."""
        p, v = [], int(self.req_node[r])
        while v >= 0:
            p.append(v)
            v = self.nodes[v].parent
        return p[::-1]

    def kv_len(self) -> np.ndarray:
        return np.array([sum(self.nodes[v].length for v in self.path(r)) + int(self.suffix_len[r])
                         for r in range(self.bs)])

    def stats(self) -> dict:
        """Workload statistics that a scheduler can compute cheaply (used by the selector)."""
        kv = self.kv_len()
        n_desc = np.array([n.hi - n.lo for n in self.nodes]) if self.nodes else np.zeros(0)
        lens = np.array([n.length for n in self.nodes]) if self.nodes else np.zeros(0)
        shared_tok_logical = int((n_desc * lens).sum())        # tokens read through shared nodes (flat)
        shared_tok_distinct = int(lens.sum())                  # distinct shared tokens
        uniq = int(self.suffix_len.sum())
        total_logical = int(kv.sum())
        depth = max([n.depth for n in self.nodes], default=-1) + 1
        return dict(
            bs=self.bs, n_nodes=len(self.nodes), depth=depth,
            kv_mean=float(kv.mean()), kv_max=int(kv.max()), kv_cv=float(kv.std() / kv.mean()),
            suffix_mean=float(self.suffix_len.mean()),
            suffix_cv=float(self.suffix_len.std() / max(1e-9, self.suffix_len.mean())),
            total_tok_logical=total_logical,
            total_tok_distinct=shared_tok_distinct + uniq,
            shared_tok_logical=shared_tok_logical,
            shared_tok_distinct=shared_tok_distinct,
            shared_ratio=shared_tok_logical / max(1, total_logical),  # fraction of KV reads that are shared
            dedup_factor=total_logical / max(1, shared_tok_distinct + uniq),
            redundant_tok=shared_tok_logical - shared_tok_distinct,   # re-reads saved by perfect sharing
            mean_group=float((n_desc * lens).sum() / max(1, lens.sum())) if len(lens) else 0.0,
            qo_total=int(self.qo_len.sum()),
        )

    def validate(self):
        assert (self.suffix_len >= 1).all()
        for n in self.nodes:
            assert n.length > 0 and n.length % PAGE == 0, n
            assert n.hi > n.lo
        for r in range(self.bs):
            for v in self.path(r):
                assert self.nodes[v].lo <= r < self.nodes[v].hi
        return self


# ---------------------------------------------------------------------- helpers
def _round_page(x: float) -> int:
    return int(max(PAGE, PAGE * round(float(x) / PAGE)))


def gen_suffix_lengths(dist: str, n: int, mean: float, rng: np.random.Generator) -> np.ndarray:
    """Unique-suffix lengths, same three shapes as Exp1's gen_lengths (constant / uniform / skewed).
    skewed = truncated discrete power law on [mean/64, 16*mean], exponent solved for the mean
    (identical to bench_fig8.gen_lengths), rescaled to the exact target mean."""
    mean = max(1.0, float(mean))
    if dist == "constant":
        lens = np.full(n, mean)
    elif dist == "uniform":
        lens = rng.uniform(mean / 2, mean * 1.5, n)  # mean-preserving (Exp1 uses [m/2, m])
    elif dist == "skewed":
        lmin, lmax = max(1, int(mean // 64)), max(2, int(mean * 16))
        support = np.arange(lmin, lmax + 1, dtype=np.float64)

        def mean_for(a):
            p = support ** (-a)
            return (support * p).sum() / p.sum()
        lo, hi = 0.0, 4.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if mean_for(mid) > mean:
                lo = mid
            else:
                hi = mid
        p = support ** (-(lo + hi) / 2)
        raw = rng.choice(support, size=n, p=p / p.sum())
        lens = raw / raw.mean() * mean
    else:
        raise ValueError(dist)
    return np.clip(np.round(lens), 1, None).astype(np.int64)


def _finalize(nodes: List[Node], req_node: List[int], suffix, qo_len, meta) -> Workload:
    """Compute [lo, hi) of every node from req_node (requests must already be in DFS order)."""
    req_node = np.asarray(req_node, dtype=np.int64)
    # the qo_len new tokens of a request are part of its unique suffix
    suffix = np.maximum(np.asarray(suffix, dtype=np.int64), np.asarray(qo_len, dtype=np.int64))
    for n in nodes:
        n.lo, n.hi = 1 << 60, -1
    for r, v in enumerate(req_node):
        while v >= 0:
            nd = nodes[v]
            nd.lo, nd.hi = min(nd.lo, r), max(nd.hi, r + 1)
            v = nd.parent
    # drop nodes without requests (can happen in random traces)
    keep = [n for n in nodes if n.hi > n.lo]
    remap = {n.id: i for i, n in enumerate(keep)}
    for n in keep:
        n.id = remap[n.id]
        n.parent = remap.get(n.parent, -1) if n.parent >= 0 else -1
    req_node = np.array([remap[v] if v >= 0 else -1 for v in req_node], dtype=np.int64)
    w = Workload(keep, req_node, np.asarray(suffix, dtype=np.int64),
                 np.asarray(qo_len, dtype=np.int64), meta)
    # contiguity check (DFS order)
    for n in w.nodes:
        members = [r for r in range(n.lo, n.hi) if n.id in w.path(r)]
        assert len(members) == n.hi - n.lo, "requests below a node are not contiguous"
    return w.validate()


# ---------------------------------------------------------------------- generator 1: controlled tree
def regular_tree(level_lens: List[int], fanouts: List[int], suffix_mean: float,
                 suffix_dist: str = "constant", qo_len: int = 1, seed: int = 0) -> Workload:
    """Regular prefix tree.

    level_lens[i]: tokens of every node at shared level i (0 = no shared tokens at that level,
                   e.g. a forest of independent prompts uses level_lens=[0, P]).
    fanouts[i]:    children per node at level i; fanouts[-1] = requests per deepest node.
                   Number of shared levels = len(fanouts) = len(level_lens); bs = prod(fanouts).
    Example: system prompt 2048 shared by 4 agents, each with 512 task tokens and 8 parallel
             branches:  level_lens=[2048, 512], fanouts=[4, 8]  -> bs = 32.
    The paper's parallel generation (G prompts of length P, n samples each):
             level_lens=[0, P], fanouts=[G, n].
    """
    assert len(level_lens) == len(fanouts)
    rng = np.random.default_rng(seed)
    nodes: List[Node] = []
    req_node: List[int] = []

    def rec_child(level: int, parent: int):
        L = level_lens[level]
        me = parent
        if L > 0:
            me = len(nodes)
            nodes.append(Node(me, parent, (nodes[parent].depth + 1) if parent >= 0 else 0, _round_page(L)))
        for _ in range(fanouts[level]):
            if level + 1 == len(fanouts):
                req_node.append(me)
            else:
                rec_child(level + 1, me)

    # level 0: a single root unless level_lens[0] == 0 (then: forest below a virtual root)
    rec_child(0, -1)
    bs = len(req_node)
    suffix = gen_suffix_lengths(suffix_dist, bs, suffix_mean, rng)
    meta = dict(kind="regular", level_lens=list(level_lens), fanouts=list(fanouts),
                suffix_mean=suffix_mean, suffix_dist=suffix_dist, seed=seed)
    return _finalize(nodes, req_node, suffix, np.full(bs, qo_len), meta)


def ratio_tree(total_ctx: int, shared_ratio: float, bs: int, depth: int = 1, branching: Optional[int] = None,
               suffix_dist: str = "constant", qo_len: int = 1, seed: int = 0,
               level_split: str = "equal") -> Workload:
    """Convenience wrapper for the grids: every request has (on average) total_ctx tokens, a
    fraction shared_ratio of which is shared prefix spread over `depth` shared levels.

    depth = 1: one prefix shared by all bs requests.
    depth > 1: fan-out `branching` at every level below the root; the last level gets the
               remaining factor so that prod(fanouts) == bs (bs must be divisible).
    level_split: 'equal' (same tokens per level) or 'geometric' (root gets half, next quarter, ...).
    """
    S = shared_ratio * total_ctx
    U = max(1.0, total_ctx - S)
    if depth == 1:
        fanouts = [bs]
    else:
        b = branching or 2
        inner = [b] * (depth - 1)
        rest = bs // int(np.prod(inner))
        assert rest >= 1 and rest * int(np.prod(inner)) == bs, (bs, depth, b)
        fanouts = inner + [rest]
    if level_split == "equal":
        w = np.ones(depth)
    else:
        w = 0.5 ** np.arange(depth)
    w = w / w.sum()
    lens = [int(round(S * x)) for x in w] if S > 0 else [0] * depth
    lens = [(_round_page(L) if L >= PAGE / 2 else 0) for L in lens]
    wl = regular_tree(lens, fanouts, U, suffix_dist, qo_len, seed)
    wl.meta.update(total_ctx=total_ctx, shared_ratio_target=shared_ratio, depth_target=depth,
                   branching=branching or bs, level_split=level_split)
    return wl


# ---------------------------------------------------------------------- generator 2: random agent traces
def agent_trace(seed: int, max_bs: int = 256, qo_len: int = 1) -> Workload:
    """Randomized, irregular agent batch (used as held-out evaluation set).

    One decode step of a serving engine that hosts a mix of agent sessions:
      * 1-3 "applications", each with its own system prompt + tool descriptions
        (log-uniform 256..12k tokens); with prob. 0.15 an application has no shared prompt.
      * per application 1-24 tasks / agent sessions with private context (log-uniform 0..4k;
        0 means the task adds nothing shared, i.e. requests attach to the app prompt directly).
      * per task: either a single linear conversation, or a branching step
        (parallel tool calls / tree-of-thought / n samples) with 2..16 branches,
        optionally branching again (depth up to 4 shared levels in total).
      * every request has a unique suffix: multi-turn tail + generated tokens,
        drawn from a heavy-tailed (log-normal) distribution, median 64..1024.
    """
    rng = np.random.default_rng(10_000 + seed)
    max_bs = int(round(np.exp(rng.uniform(np.log(4), np.log(max_bs)))))  # batch-size cap, log-uniform
    nodes: List[Node] = []
    req_node: List[int] = []
    suffix: List[int] = []
    suf_median = float(np.exp(rng.uniform(np.log(32), np.log(1024))))
    suf_sigma = rng.uniform(0.2, 1.5)

    def new_node(parent, L):
        d = nodes[parent].depth + 1 if parent >= 0 else 0
        nodes.append(Node(len(nodes), parent, d, _round_page(L)))
        return len(nodes) - 1

    def add_req(parent):
        req_node.append(parent)
        suffix.append(int(max(1, round(rng.lognormal(np.log(suf_median), suf_sigma)))))

    def loguni(a, b):
        return float(np.exp(rng.uniform(np.log(a), np.log(b))))

    n_apps = int(rng.integers(1, 4))
    for _ in range(n_apps):
        if len(req_node) >= max_bs:
            break
        app = new_node(-1, loguni(256, 12288)) if rng.random() > 0.15 else -1
        n_tasks = int(np.clip(rng.geometric(1 / 6), 1, 24))
        for _ in range(n_tasks):
            if len(req_node) >= max_bs:
                break
            task = app
            if rng.random() < 0.8:
                task = new_node(app, loguni(64, 4096))
            mode = rng.random()
            if mode < 0.35:            # linear conversation: one request
                add_req(task)
            else:                      # branching (parallel tool calls / ToT / n samples)
                nb = int(rng.integers(2, 17))
                for _ in range(nb):
                    if len(req_node) >= max_bs:
                        break
                    if rng.random() < 0.3:     # second branching level
                        br = new_node(task, loguni(16, 1024))
                        for _ in range(int(rng.integers(2, 5))):
                            if len(req_node) >= max_bs:
                                break
                            add_req(br)
                    else:
                        add_req(task)
    if not req_node:
        add_req(-1)
    meta = dict(kind="agent_trace", seed=seed, suf_median=suf_median, suf_sigma=suf_sigma)
    return _finalize(nodes, req_node, suffix, np.full(len(req_node), qo_len), meta)



# ---------------------------------------------------------------------- config -> workload (shared by bench + analysis)
def make_workload(c: dict) -> Workload:
    def g(k, d=None):
        v = c.get(k, d)
        try:
            if v != v:  # NaN from pandas
                return d
        except Exception:
            pass
        return v
    qo = int(g("qo", 1) or 1)
    gen = g("gen")
    if gen == "ratio":
        return ratio_tree(int(g("T")), float(g("r")), int(g("bs")), depth=int(g("depth")), branching=int(g("b")),
                          suffix_dist=g("dist"), qo_len=qo, seed=int(g("seed", 0)))
    if gen == "pargen":
        return regular_tree([0, int(g("P"))], [int(g("G")), int(g("n"))], float(g("suffix_mean")), g("dist"), qo,
                            int(g("seed", 0)))
    if gen == "trace":
        return agent_trace(int(g("seed")), qo_len=qo)
    raise ValueError(gen)


def node_threshold_set(wl: Workload, tau: float):
    """Materialize node v iff its redundant reads (n_v - 1) * L_v >= tau tokens (and n_v >= 2)."""
    return [n.id for n in wl.nodes if (n.hi - n.lo) >= 2 and (n.hi - n.lo - 1) * n.length >= tau]

if __name__ == "__main__":
    w = regular_tree([2048, 512], [4, 8], 256, "skewed", seed=1)
    print(w.bs, len(w.nodes), w.stats())
    w = ratio_tree(4096, 0.9, 64, depth=3, branching=4, suffix_dist="skewed")
    print(w.bs, [(n.depth, n.length, n.hi - n.lo) for n in w.nodes][:6], w.stats())
    w = regular_tree([0, 1024], [8, 4], 128)
    print("forest", w.bs, len(w.nodes), w.stats()["shared_ratio"])
    for s in range(5):
        w = agent_trace(s)
        st = w.stats()
        print("trace", s, st["bs"], st["n_nodes"], st["depth"], round(st["shared_ratio"], 3),
              round(st["dedup_factor"], 2), int(st["kv_mean"]))
