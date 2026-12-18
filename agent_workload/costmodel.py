"""
Cost model + plan selector for shared-prefix attention (pure numpy; no GPU needed).

A *plan* is (M, r_kind): the set M of internal tree nodes that are materialized as shared
("cascade") segments of the single multi-query prefill launch, and the decode kernel used for the
remainder (r_kind = 'cc' CUDA-core or 'tc' tensor-core). M = {} is the single-format (flat) plan.

Per-plan features (bytes are per layer, bpt = 2 * Hkv * D * 2 bytes per token):
  R_dist   distinct KV bytes read by the remainder (flat) launch
  R_red    redundant re-reads in the remainder launch: shared pages that several requests of the
           flat launch read again (these may hit in L2)
  R_red_big  part of R_red coming from nodes whose KV is larger than half the L2 (25 MB)
  P_bytes  KV bytes of the materialized nodes (each read once by the shared launch)
  P_flops  tensor-core FLOPs of the shared launch: 4 * (n_v * Hq) * L_v * D per node
  n_states attention states merged by the merge kernel (sum of n_v over M)
  bs       number of requests
Model:  t_us = c[kind, fused?] + a_kind . features   (fitted with non-negative least squares on
relative error, see fit()). Because the model is additive over nodes, the best M is found greedily:
node v is materialized iff its marginal gain is positive (closed form, see node_gain()).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

D = 128
L2_HALF = 25e6
FEATS = ["R_dist", "R_red_small", "R_red_big", "P_bytes", "P_flops", "n_states", "bs"]


def plan_features(wl, M: Sequence[int], hq: int, hk: int) -> Dict[str, float]:
    bpt = 2 * hk * D * 2
    Mset = set(int(v) for v in M)
    n_desc = np.array([n.hi - n.lo for n in wl.nodes], dtype=np.float64)
    lens = np.array([n.length for n in wl.nodes], dtype=np.float64)
    in_m = np.array([n.id in Mset for n in wl.nodes], dtype=bool) if wl.nodes else np.zeros(0, bool)
    rest = ~in_m
    node_bytes = lens * bpt
    big = node_bytes > L2_HALF
    suf = float(wl.suffix_len.sum())
    f = dict(
        R_dist=(suf + lens[rest].sum()) * bpt,
        R_red_small=((n_desc - 1) * lens * bpt)[rest & ~big].sum(),
        R_red_big=((n_desc - 1) * lens * bpt)[rest & big].sum(),
        P_bytes=node_bytes[in_m].sum(),
        P_flops=(4.0 * n_desc * hq * lens * D)[in_m].sum(),
        n_states=n_desc[in_m].sum(),
        bs=float(wl.bs),
    )
    f["fused"] = float(in_m.any())
    return f


@dataclass
class CostModel:
    coef: Dict[str, np.ndarray]       # kind -> coefficients for [const_flat, const_fused] + FEATS
    scale: np.ndarray                 # feature scaling used in the fit

    def predict(self, f: Dict[str, float], kind: str) -> float:
        x = self._x(f)
        return float(x @ self.coef[kind])

    def _x(self, f):
        return np.array([1.0 - f["fused"], f["fused"]] + [f[k] for k in FEATS]) / self.scale

    def to_json(self):
        return json.dumps(dict(coef={k: v.tolist() for k, v in self.coef.items()}, scale=self.scale.tolist(),
                               feats=["const_flat", "const_fused"] + FEATS))

    @staticmethod
    def from_json(s):
        d = json.loads(s)
        return CostModel({k: np.array(v) for k, v in d["coef"].items()}, np.array(d["scale"]))

    # ------------------------------------------------------------------ interpretable form
    def per_unit(self, kind):
        """Coefficients in physical units: us per MB for byte features, us per TFLOP, us per state."""
        c = self.coef[kind] / self.scale
        names = ["const_flat", "const_fused"] + FEATS
        out = {}
        for n, v in zip(names, c):
            if n in ("R_dist", "R_red_small", "R_red_big", "P_bytes"):
                out[n + " [us/MB]"] = v * 1e6
            elif n == "P_flops":
                out[n + " [us/TFLOP]"] = v * 1e12
            else:
                out[n + " [us]"] = v
        return out


def nnls(A, b, iters=3000):
    """Non-negative least squares (projected gradient / Lawson-Hanson via scipy if present)."""
    try:
        from scipy.optimize import nnls as _nnls
        return _nnls(A, b, maxiter=50 * A.shape[1])[0]
    except Exception:
        x = np.zeros(A.shape[1])
        L = np.linalg.norm(A, 2) ** 2
        for _ in range(iters):
            x = np.maximum(0, x - (A.T @ (A @ x - b)) / L)
        return x


def fit(rows: List[dict], kinds=("cc", "tc")) -> CostModel:
    """rows: dicts with feature keys + 'kind' + 'time_us'. Minimizes relative squared error."""
    allx = np.array([[1.0 - r["fused"], r["fused"]] + [r[k] for k in FEATS] for r in rows])
    scale = np.maximum(allx.max(0), 1e-9)
    coef = {}
    for kind in kinds:
        sel = [i for i, r in enumerate(rows) if r["kind"] == kind]
        X = allx[sel] / scale
        y = np.array([rows[i]["time_us"] for i in sel])
        w = 1.0 / y
        coef[kind] = nnls(X * w[:, None], y * w)
    return CostModel(coef, scale)


def node_gain(model: CostModel, wl, v: int, hq: int, hk: int, kind: str) -> float:
    """Predicted time saved (us) by materializing node v (positive = materialize). Exact for the
    additive model: difference of the feature vector with and without v, times coefficients."""
    c = model.coef[kind] / model.scale
    names = ["const_flat", "const_fused"] + FEATS
    ci = {n: c[i] for i, n in enumerate(names)}
    bpt = 2 * hk * D * 2
    nd = wl.nodes[v]
    n, L = nd.hi - nd.lo, nd.length
    red = (n - 1) * L * bpt
    red_coef = ci["R_red_big"] if L * bpt > L2_HALF else ci["R_red_small"]
    saved = ci["R_dist"] * L * bpt + red_coef * red
    cost = ci["P_bytes"] * L * bpt + ci["P_flops"] * 4.0 * n * hq * L * D + ci["n_states"] * n
    return saved - cost


def select(model: CostModel, wl, hq: int, hk: int, kinds=("cc", "tc")):
    """Return (M, kind, predicted_us): greedy node selection per remainder kind, then the best of
    {flat, fused(M)} over kinds. O(#nodes)."""
    best = None
    for kind in kinds:
        M = [nd.id for nd in wl.nodes if (nd.hi - nd.lo) >= 2 and node_gain(model, wl, nd.id, hq, hk, kind) > 0]
        for MM in ([], M) if M else ([],):
            t = model.predict(plan_features(wl, MM, hq, hk), kind)
            if best is None or t < best[2]:
                best = (MM, kind, t)
    return best
