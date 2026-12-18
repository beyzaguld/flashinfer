"""
Low-overhead launch path for FlashInfer 0.2.0 wrappers.

In FlashInfer 0.2.0 every run() goes through (1) the wrapper's Python argument handling and
(2) a torch.library.custom_op registered op (`flashinfer::<uri>_run`). With torch 2.4 the
custom-op dispatcher costs ~150 us of host time per call (measured in bench_grid: launch_us of
FlashInfer run() is 180-260 us while FA2/FA3 need 10-18 us). In eager mode this is paid on
every layer and dominates short decode kernels.

FastRun records, once per plan(), the exact argument list that run() passes to the custom op,
and afterwards calls the op's underlying Python function (`CustomOpDef._init_fn`, i.e. the
function that was decorated) directly, substituting only q / k / v. The same pybind kernel entry
point and the same plan_info / workspace buffers are used, so the GPU work is bit-identical;
the only thing skipped is the dispatcher and the per-call Python checks. It is CUDA-graph safe.
"""
from types import SimpleNamespace

import torch


class _Recorder:
    def __init__(self, real, dry):
        self._real = real
        self._dry = dry
        self.calls = []

    def __getattr__(self, name):
        real_attr = getattr(self._real, name)
        if name == "plan":
            return real_attr

        def rec(*args):
            self.calls.append((name, args))
            return None if self._dry else real_attr(*args)
        return rec


def _raw(op):
    """Underlying Python function of a torch.library custom op (or the function itself)."""
    return getattr(op, "_init_fn", op)


class FastRun:
    """fr = FastRun(wrapper); after every wrapper.plan(...): fr.capture(q, k, v); then fr(q, k, v).

    k, v: for paged decode pass the K and V page tensors separately (e.g. kv[:, 0], kv[:, 1] of an
    NHD [pages, 2, page, H, D] cache, or the two tensors of a tuple cache); for ragged prefill the
    ragged K and V."""

    def __init__(self, wrapper, kind):
        assert kind in ("decode", "ragged")
        self.w = wrapper
        self.kind = kind
        self.fn = None

    def capture(self, q, k, v, dry=False):
        """Record the op call of w.run(). dry=True does not launch the kernel (use it right after
        every plan() in a serving loop; costs ~20-40 us of host time once per step)."""
        w = self.w
        real = w._cached_module
        rec = _Recorder(real, dry)
        w._cached_module = rec
        try:
            if self.kind == "decode":
                w.run(q, (k, v))
            else:
                w.run(q, k, v)
        finally:
            w._cached_module = real
        assert len(rec.calls) == 1, rec.calls
        name, args = rec.calls[0]
        args = list(args)
        pos = {}
        for nm, t in (("q", q), ("k", k), ("v", v)):
            hits = [i for i, a in enumerate(args) if a is t]
            assert len(hits) == 1, (nm, hits)
            pos[nm] = hits[0]
        self.fn = _raw(getattr(real, name))
        self.args = args
        self.pq, self.pk, self.pv = pos["q"], pos["k"], pos["v"]
        return self

    def __call__(self, q, k, v):
        a = self.args
        a[self.pq] = q
        a[self.pk] = k
        a[self.pv] = v
        return self.fn(*a)
