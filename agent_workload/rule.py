"""Closed-form version of the selection rule implied by the fitted cost model (prints thresholds)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import costmodel as CM
RES = os.path.join(HERE, "..", "results", "agent")
m = CM.CostModel.from_json(open(os.path.join(RES, sys.argv[1] if len(sys.argv) > 1 else "costmodel.json")).read())
names = ["const_flat", "const_fused"] + CM.FEATS
for kind in ("cc", "tc"):
    c = dict(zip(names, m.coef[kind] / m.scale))
    print(f"--- remainder kernel {kind}")
    fixed = c["const_fused"] - c["const_flat"]
    print(f"  fixed extra cost of a cascade plan (2 more kernels + merge): {fixed:.1f} us")
    for hname, hq, hk in (("GQA4", 32, 8), ("MHA", 32, 32), ("GQA8", 16, 2)):
        g = hq / hk
        bpt = 4 * hk * 128
        # gain per MB of node KV for a node with n descendants (small node: L2-resident re-reads)
        a = (c["R_dist"] - c["P_bytes"] - c["R_red_small"]) * 1e6
        b = (c["R_red_small"] - c["P_flops"] * g) * 1e6     # per descendant
        nstar = -a / b if b > 0 else np.inf
        print(f"  {hname}: gain(v) = ({b:.4f} * n_v {a:+.4f}) us per MB of node KV {-c['n_states'] * 1:+.3f} us * n_v ;"
              f" node worth materializing iff n_v >= {int(np.floor(nstar)) + 1}")
        for n in (4, 16, 64):
            per_mb = b * n + a
            if per_mb > 0:
                mb = fixed / per_mb
                print(f"      n_v={n:3d}: cascade beats flat once shared KV >= {mb:7.1f} MB/layer = {mb * 1e6 / bpt:8.0f} tokens")
