"""
Adaptive attention dispatch -- step 2/3: train dispatch policies on the training grid and
evaluate them on held-out workloads.

usage: python train_dispatch.py --raw results/adaptive/raw --out results/adaptive [--models improve_adaptive/models.json]

Regimes (candidate pool + cost) -- every pool only contains kernels that can run on the same
KV layout, except decode_all, which (like Exp1 / the paper) gives every library its preferred layout:
  decode_p16_graph  FI-CC-G, FI-TC-G                        GPU time; kernels as planned under CUDA graphs
  decode_p16_eager  FI-CC, FI-TC                            GPU time (eager, with the low-overhead launch path)
  decode_p256_graph FI-CC-G-p256, FI-TC-G-p256, FA2-paged256  GPU time, one shared page-256 cache
  decode_p256_eager FI-CC-p256, FI-TC-p256, FA2-paged256
  decode_all        FI-CC, FI-TC, FA2, FA2-paged256, FA3     GPU time (upper bound, layouts differ)
  prefill_gpu       FI-R-FA2, FI-R-FA3, FA2, FA3             GPU time (same ragged q/k/v tensors)
  prefill_eager     same, cost = eager per-call time + plan/32 (FlashInfer: stock run() path)
Policies: SGLang default, every static kernel, best static (picked on train), hand-written rules,
cost-sensitive decision tree (depth picked by grouped CV on train), per-kernel log-linear cost
model, per-kernel gradient-boosted regressor (not deployable at us cost; reference), oracle.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dispatcher import FEATURES, TreeModel, features  # noqa: E402

HQ = 32
KEY = ["mode", "batch_size", "mean_len_target", "dist", "seed", "heads"]

REGIMES = {
    "decode_p16_graph": dict(mode="decode", cands=["FI-CC-G", "FI-TC-G"], cost="gpu"),
    "decode_p16_eager": dict(mode="decode", cands=["FI-CC", "FI-TC"], cost="gpu"),
    "decode_p256_graph": dict(mode="decode", cands=["FI-CC-G-p256", "FI-TC-G-p256", "FA2-paged256"], cost="gpu"),
    "decode_p256_eager": dict(mode="decode", cands=["FI-CC-p256", "FI-TC-p256", "FA2-paged256"], cost="gpu"),
    "decode_all": dict(mode="decode", cands=["FI-CC", "FI-TC", "FA2", "FA2-paged256", "FA3"], cost="gpu"),
    "prefill_gpu": dict(mode="prefill", cands=["FI-R-FA2", "FI-R-FA3", "FA2", "FA3"], cost="gpu"),
    "prefill_eager": dict(mode="prefill", cands=["FI-R-FA2", "FI-R-FA3", "FA2", "FA3"], cost="eager"),
    "prefill_eager_fast": dict(mode="prefill", cands=["FI-R-FA2", "FI-R-FA3", "FA2", "FA3"], cost="eager_fast"),
}


def sglang_default(regime, group):
    """What SGLang + FlashInfer 0.2 would run. Decode: tensor cores iff GQA group >= 4
    (sglang flashinfer_backend should_use_tensor_core). Prefill: FlashInfer wrapper backend 'auto',
    which selects the FA3 template on sm90."""
    if regime.startswith("decode"):
        tc = group >= 4
        return {"decode_p16_graph": ("FI-TC-G" if tc else "FI-CC-G"),
                "decode_p16_eager": ("FI-TC" if tc else "FI-CC"),
                "decode_p256_graph": ("FI-TC-G-p256" if tc else "FI-CC-G-p256"),
                "decode_p256_eager": ("FI-TC-p256" if tc else "FI-CC-p256"),
                "decode_all": ("FI-TC" if tc else "FI-CC")}[regime]
    return "FI-R-FA3"


def default_spec(regime):
    """Runtime description of the SGLang default (used by guarded leaves)."""
    if regime.startswith("decode"):
        return dict(tc_if_group_ge=4, tc=sglang_default(regime, 4), cc=sglang_default(regime, 1))
    return dict(fixed=sglang_default(regime, 1))


# ----------------------------------------------------------------------------- hand-written rules
def rules(regime, f):
    """Rules written from Exp1 findings and the *training* heatmaps (results/adaptive/fig_best_*).
    f: dict of features."""
    bs, mean, mx, cv, g = 2 ** f["log2_bs"], 2 ** f["log2_mean"], 2 ** f["log2_max"], f["cv"], f["group"]
    kvh = 2 ** f["log2_kv_heads"]
    ctas = bs * kvh  # one CTA per (request, kv head) without split-KV
    if regime in ("decode_p16_graph", "decode_p16_eager", "decode_p256_graph", "decode_p256_eager"):
        sfx = {"decode_p16_graph": "-G", "decode_p16_eager": "", "decode_p256_graph": "-G-p256",
               "decode_p256_eager": "-p256"}[regime]
        has_fa = "p256" in regime
        # tensor cores pay off once the batch alone fills the GPU and the group is large
        tc = (g >= 4 and ctas >= 132) or (g >= 8 and mean <= 512)
        k = f"FI-{'TC' if tc else 'CC'}{sfx}"
        if has_fa and cv < 0.3 and ctas >= 132:   # balanced, GPU already full: FA2 is as good
            k = "FA2-paged256"
        return k
    if regime == "decode_all":
        if cv >= 0.5 and bs >= 8:          # skew: FlashInfer's balanced split-KV wins (Exp1)
            return "FI-TC" if (g >= 4 and ctas >= 132) else "FI-CC"
        return "FA3"                         # small / balanced: FA3 (Exp1: 1.1-1.4x on tiny batches)
    if regime.startswith("prefill"):
        if regime == "prefill_eager" and bs * mean <= 4096:
            return "FA3"                     # tiny prefill: FlashInfer's ~190 us host overhead dominates
        if cv >= 0.5 and bs >= 4:
            return "FI-R-FA3"
        return "FA3"
    raise ValueError(regime)


# ----------------------------------------------------------------------------- data
def load(raw):
    dfs = []
    for p in sorted(glob.glob(os.path.join(raw, "*.csv"))):
        b = os.path.basename(p)
        if b.startswith(("smoke", "simtest", "sim_")):
            continue
        d = pd.read_csv(p)
        d["set"] = ("train" if "_train_" in b else "test_unseen" if "_test_" in b
                    else "test_lognormal" if "_lognorm_" in b else "other")
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True)
    bad = d[d.correct != True]  # noqa: E712
    if len(bad):
        print(f"[warn] {len(bad)} incorrect rows dropped:", bad[["kernel"] + KEY].head())
    d = d[d.correct == True]  # noqa: E712
    return d


def wide(d, regime):
    R = REGIMES[regime]
    sub = d[(d["mode"] == R["mode"]) & d.kernel.isin(R["cands"])].copy()
    if sub.empty:
        return pd.DataFrame(), None, None
    if R["cost"] == "gpu":
        sub["cost"] = sub.gpu_us
    elif R["cost"] == "eager":  # eager per-call time, plan amortised over 32 layers (stock run path)
        sub["cost"] = sub.eager_us + sub.plan_us / 32
    else:  # same with FlashInfer's low-overhead launch path (fastpath.FastRun)
        sub["cost"] = sub.eager_fast_us + sub.plan_us / 32
    w = sub.pivot_table(index=KEY + ["set"], columns="kernel", values="cost", aggfunc="first")
    meta = sub.groupby(KEY + ["set"]).agg(lens=("lens", "first"), group=("group", "first"),
                                          num_kv_heads=("num_kv_heads", "first")).reindex(w.index)
    n0 = len(w)
    w = w.dropna(subset=R["cands"])
    meta = meta.loc[w.index]
    if n0 - len(w):
        print(f"  {regime}: {n0-len(w)} workloads dropped (a candidate missing, e.g. padded cache too large)")
    X = np.array([features(list(map(int, l.split())), HQ, int(k)) for l, k in zip(meta.lens, meta.num_kv_heads)])
    return w[R["cands"]].reset_index(), X, meta.group.values


# ----------------------------------------------------------------------------- learned models
def fit_tree(X, T, cands, depth, min_leaf=3):
    best = T.argmin(1)
    srt = np.sort(T, 1)
    # cost-sensitive: weight = how much is lost by NOT picking the best (log of 2nd-best / best)
    wgt = np.log(srt[:, 1] / srt[:, 0]) + 1e-3
    clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf, random_state=0)
    clf.fit(X, best, sample_weight=wgt)
    return clf


def guard_leaves(clf, X, T, base, min_gain=1.01):
    """Per leaf: keep the tree's choice only if, on the training samples in that leaf, it beats the
    SGLang default by >= 1% (geomean); otherwise fall back to the default (leaf class -1)."""
    leaf_id = clf.apply(X)
    t = clf.tree_
    out = {}
    for n in np.unique(leaf_id):
        m = leaf_id == n
        c = int(clf.classes_[np.argmax(t.value[n][0])])
        gain = np.exp(np.mean(np.log(T[m, base[m]] / T[m, c])))
        out[int(n)] = c if gain >= min_gain else -1
    return out


def tree_to_json(clf, cands, desc, guard=None, default=None):
    t = clf.tree_
    leaf = [int(clf.classes_[np.argmax(v[0])]) for v in t.value]
    if guard is not None:
        leaf = [guard.get(i, c) for i, c in enumerate(leaf)]
    return dict(type="tree", desc=desc, features=FEATURES, feature=[int(x) for x in t.feature],
                threshold=[float(x) for x in t.threshold], left=[int(x) for x in t.children_left],
                right=[int(x) for x in t.children_right], leaf_class=leaf, classes=list(cands),
                default=default)


def loglin_design(X):
    return np.column_stack([X, X[:, [0]] * X[:, [6]], X[:, [3]] * X[:, [0]], X[:, [8]] ** 2, X[:, [9]] ** 2,
                            np.maximum(X[:, [9]], 0)])


class LogLin:
    def fit(self, X, T):
        self.m = [Ridge(alpha=1e-2).fit(loglin_design(X), np.log(T[:, j])) for j in range(T.shape[1])]
        return self

    def predict(self, X):
        Z = loglin_design(X)
        return np.column_stack([m.predict(Z) for m in self.m]).argmin(1)


class GBT:
    def fit(self, X, T):
        self.m = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, np.log(T[:, j]))
                  for j in range(T.shape[1])]
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.m]).argmin(1)


def cv_depth(X, T, cands, groups, depths=(1, 2, 3, 4, 5, 6, 8, 10)):
    res = {}
    gkf = GroupKFold(n_splits=5)
    for dpt in depths:
        regs = []
        for tr, te in gkf.split(X, groups=groups):
            clf = fit_tree(X[tr], T[tr], cands, dpt)
            pick = clf.predict(X[te])
            regs.append(np.log(T[te, :][np.arange(len(te)), pick] / T[te].min(1)))
        res[dpt] = float(np.exp(np.mean(np.concatenate(regs))))
    # smallest depth within 0.5% of the best CV regret (prefer simple, cheap trees). Sensitivity: with
    # 0.1% the depths become 10/5/8/8/8/3/2/5 and held-out results change by <= +-0.4% except
    # prefill_eager_fast (0.995 -> 1.005); see ADAPTIVE_SUMMARY.md.
    bestv = min(res.values())
    dsel = min(d for d, v in res.items() if v <= bestv * 1.005)
    return dsel, res


# ----------------------------------------------------------------------------- evaluation
def evaluate(regime, W, X, groups, policies, cands):
    T = W[cands].values
    base = np.array([cands.index(sglang_default(regime, g)) for g in groups])
    tb = T[np.arange(len(T)), base]
    to = T.min(1)
    rows = []
    for name, pick in policies.items():
        tp = T[np.arange(len(T)), pick]
        sp = tb / tp
        rows.append(dict(policy=name, n=len(T),
                         gm_speedup_vs_sglang=float(np.exp(np.mean(np.log(sp)))),
                         total_time_speedup_vs_sglang=float(tb.sum() / tp.sum()),
                         gm_regret_vs_oracle=float(np.exp(np.mean(np.log(tp / to)))),
                         p95_regret=float(np.quantile(tp / to, 0.95)),
                         max_regret=float((tp / to).max()),
                         frac_within_2pct_oracle=float(np.mean(tp <= to * 1.02)),
                         worst_slowdown_vs_sglang=float((tp / tb).max()),
                         frac_slower_than_sglang_2pct=float(np.mean(tp > tb * 1.02))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/adaptive/raw")
    ap.add_argument("--out", default="results/adaptive")
    ap.add_argument("--models", default="improve_adaptive/models.json")
    a = ap.parse_args()
    d = load(a.raw)
    print("rows per set/mode:\n", d.groupby(["set", "mode"]).size())
    models, all_eval, picks_out, cvinfo = {}, [], [], {}
    for regime, R in REGIMES.items():
        cands = R["cands"]
        W, X, G = wide(d, regime)
        if W.empty:
            continue
        tr = (W["set"] == "train").values
        if tr.sum() < 20:
            print(f"[skip] {regime}: only {tr.sum()} training workloads")
            continue
        T = W[cands].values
        groups_cv = (W.batch_size.astype(str) + "_" + W.mean_len_target.astype(str)).values
        dsel, cvres = cv_depth(X[tr], T[tr], cands, groups_cv[tr])
        cvinfo[regime] = dict(selected_depth=dsel, cv_gm_regret=cvres)
        tree = fit_tree(X[tr], T[tr], cands, dsel)
        tj = tree_to_json(tree, cands, f"{regime}: cost-sensitive CART depth {dsel} (grouped 5-fold CV)")
        models[regime] = tj
        tm = TreeModel(tj)
        base_tr = np.array([cands.index(sglang_default(regime, g)) for g in G[tr]])
        guard = guard_leaves(tree, X[tr], T[tr], base_tr)
        dflt = default_spec(regime)
        gj = tree_to_json(tree, cands, f"{regime}: guarded CART depth {dsel} (leaves that do not beat the "
                          f"SGLang default by >=1% on train fall back to it)", guard, dflt)
        gm_ = TreeModel(gj)
        models[regime] = gj
        models[regime + "_unguarded"] = tj
        # deployable tree evaluated through the exported runtime model (guards against export bugs)
        tree_pick = np.array([cands.index(tm.predict(list(x))) for x in X])
        assert (tree_pick == tree.predict(X)).all()
        ll = LogLin().fit(X[tr], T[tr])
        gbt = GBT().fit(X[tr], T[tr])
        # best static on train
        gm = np.exp(np.mean(np.log(T[tr] / T[tr].min(1, keepdims=True)), 0))
        best_static = int(np.argmin(gm))
        fdicts = [dict(zip(FEATURES, x)) for x in X]
        pol_all = {"SGLang default": np.array([cands.index(sglang_default(regime, g)) for g in G])}
        for j, c in enumerate(cands):
            pol_all[f"always {c}"] = np.full(len(W), j)
        pol_all[f"best static ({cands[best_static]})"] = np.full(len(W), best_static)
        pol_all["hand rules"] = np.array([cands.index(rules(regime, f)) for f in fdicts])
        pol_all[f"tree (depth {dsel})"] = tree_pick
        pol_all["guarded tree"] = np.array([cands.index(gm_.predict(list(x))) for x in X])
        pol_all["log-linear cost model"] = ll.predict(X)
        pol_all["GBT cost model"] = gbt.predict(X)
        pol_all["oracle"] = T.argmin(1)
        for st in ["train", "test_unseen", "test_lognormal", "test_all"]:
            m = (W["set"] != "train").values if st == "test_all" else (W["set"] == st).values
            if m.sum() == 0:
                continue
            ev = evaluate(regime, W[m], X[m], G[m], {k: v[m] for k, v in pol_all.items()}, cands)
            ev.insert(0, "set", st)
            ev.insert(0, "regime", regime)
            all_eval.append(ev)
        P = W.copy()
        for k, v in pol_all.items():
            P[f"pick|{k}"] = [cands[i] for i in v]
        P["regime"] = regime
        picks_out.append(P)
        # host cost of each deployable decision (features + model), on this machine
        lens0 = [list(map(int, s.split())) for s in d[d["mode"] == R["mode"]].lens.unique()[:200]]
        t0 = time.perf_counter()
        for L in lens0:
            tm.predict(features(L, HQ, 8))
        cvinfo[regime]["tree_decision_us_local"] = (time.perf_counter() - t0) / len(lens0) * 1e6
        print(f"\n=== {regime}: train {tr.sum()}, test {(~tr).sum()} workloads; depth {dsel}; CV {cvres}")
    ev = pd.concat(all_eval, ignore_index=True)
    os.makedirs(a.out, exist_ok=True)
    ev.to_csv(os.path.join(a.out, "dispatch_eval.csv"), index=False)
    pd.concat(picks_out, ignore_index=True).to_csv(os.path.join(a.out, "dispatch_picks.csv"), index=False)
    with open(os.path.join(a.out, "dispatch_cv.json"), "w") as f:
        json.dump(cvinfo, f, indent=1)
    with open(a.models, "w") as f:
        json.dump(models, f)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    show = ev[ev.set.isin(["test_all", "train"])][["regime", "set", "policy", "n", "gm_speedup_vs_sglang",
                                                  "total_time_speedup_vs_sglang", "gm_regret_vs_oracle",
                                                  "p95_regret", "worst_slowdown_vs_sglang"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("models ->", a.models)


if __name__ == "__main__":
    main()
