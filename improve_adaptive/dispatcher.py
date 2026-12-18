"""
Runtime part of the workload-aware adaptive attention dispatcher.

At plan time (once per generation step, before the per-layer attention calls) the serving
engine already has the per-request KV lengths on the host. From them we compute a handful of
O(batch) features and evaluate a small, pre-trained model (a depth-limited decision tree,
exported to flat arrays, or a rule set). The output is the name of the attention kernel /
configuration to use for all layers of this step.

Pure Python + numpy, no torch: the decision costs a few microseconds (measured in
bench_dispatch_overhead / sim_step).
"""
import json
import math
import operator

import numpy as np

FEATURES = ["log2_bs", "log2_mean", "log2_max", "cv", "log2_sum", "max_over_mean",
            "group", "log2_kv_heads", "log2_kv_tokens_x_heads", "log2_ctas"]

NUM_SM = 132


def features(lens, num_qo_heads, num_kv_heads):
    """lens: per-request KV length (decode) or q=kv length (causal prefill), a Python list or a
    numpy array (e.g. SGLang's seq_lens_cpu). Returns a list in FEATURES order. O(batch), a few us."""
    if isinstance(lens, np.ndarray):
        bs = lens.size
        s = float(lens.sum())
        mx = float(lens.max())
        ss = float(np.dot(lens.astype(np.float64), lens))
    else:  # pure Python is faster than list -> ndarray conversion for serving-size batches
        bs = len(lens)
        s = float(sum(lens))
        mx = float(max(lens))
        ss = float(sum(map(operator.mul, lens, lens)))
    mean = s / bs
    cv = math.sqrt(max(ss / bs - mean * mean, 0.0)) / mean
    group = num_qo_heads // num_kv_heads
    return [math.log2(bs), math.log2(mean), math.log2(mx), cv, math.log2(s), mx / mean,
            float(group), math.log2(num_kv_heads), math.log2(s * num_kv_heads),
            math.log2(bs * num_kv_heads / NUM_SM)]


class TreeModel:
    """Flat-array decision tree (exported from sklearn by train_dispatch.py)."""

    def __init__(self, d):
        self.feat = d["feature"]
        self.thr = d["threshold"]
        self.left = d["left"]
        self.right = d["right"]
        self.leaf = d["leaf_class"]
        self.classes = d["classes"]
        self.default = d.get("default")

    def predict(self, x):
        n = 0
        feat, thr, left, right = self.feat, self.thr, self.left, self.right
        while left[n] != -1:
            n = left[n] if x[feat[n]] <= thr[n] else right[n]
        c = self.leaf[n]
        if c < 0:  # guarded leaf: fall back to the engine's default heuristic
            dft = self.default
            if "fixed" in dft:
                return dft["fixed"]
            return dft["tc"] if x[6] >= dft["tc_if_group_ge"] else dft["cc"]
        return self.classes[c]


class Dispatcher:
    """d = Dispatcher.load(path); kernel = d.choose(lens, num_qo_heads, num_kv_heads)"""

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path, key):
        with open(path) as f:
            d = json.load(f)[key]
        if d["type"] == "tree":
            return cls(TreeModel(d))
        if d["type"] == "static":
            return cls(_Static(d["kernel"]))
        raise ValueError(d["type"])

    def choose(self, lens, num_qo_heads, num_kv_heads):
        return self.model.predict(features(lens, num_qo_heads, num_kv_heads))


class _Static:
    def __init__(self, k):
        self.k = k

    def predict(self, x):
        return self.k
