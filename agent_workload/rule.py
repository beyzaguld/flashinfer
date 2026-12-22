"""Closed-form version of the selection rule implied by the fitted cost model (prints thresholds)."""
import math, os, sys
from types import SimpleNamespace
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import costmodel as CM
RES = os.path.join(HERE, "..", "results", "agent")
PAGE = 16


def gain(m, n, L, hq, hk, kind):
    wl = SimpleNamespace(nodes=[SimpleNamespace(lo=0, hi=n, length=L)])
    return CM.node_gain(m, wl, 0, hq, hk, kind)


def slope(c, n, hq, hk, red):
    return (c["R_dist"] + c[red] * (n - 1) - c["P_bytes"] - c["P_flops"] * n * hq / hk) * 1e6


def candidates(c, n, hq, hk, fixed):
    bpt = 4 * hk * CM.D
    edge = int(CM.L2_HALF // bpt)
    out = []
    for red, lo, hi in (("R_red_small", 0, edge), ("R_red_big", edge + 1, math.inf)):
        s = slope(c, n, hq, hk, red)
        if s <= 0:
            continue
        L = max((fixed + c["n_states"] * n) / (s * 1e-6 * bpt), lo)
        L = math.ceil(L / PAGE) * PAGE
        if L <= hi:
            out.append(L)
    return out


def main():
    path = os.path.join(RES, sys.argv[1] if len(sys.argv) > 1 else "costmodel.json")
    m = CM.CostModel.from_json(open(path).read())
    names = ["const_flat", "const_fused"] + CM.FEATS
    for kind in ("cc", "tc"):
        c = dict(zip(names, m.coef[kind] / m.scale))
        fixed = c["const_fused"] - c["const_flat"]
        print(f"--- remainder kernel {kind}")
        print(f"  fixed extra cost of a cascade plan (2 more kernels + merge): {fixed:.1f} us; merge cost {c['n_states']:.3f} us per state")
        for hname, hq, hk in (("GQA4", 32, 8), ("MHA", 32, 32), ("GQA8", 16, 2)):
            bpt = 4 * hk * CM.D
            print(f"  {hname} ({bpt} bytes of KV per token)")
            for label, red in (("up to 25 MB", "R_red_small"), ("above 25 MB", "R_red_big")):
                a = slope(c, 0, hq, hk, red)
                b = slope(c, 1, hq, hk, red) - a
                nmin = next(n for n in range(2, 10000) if a + b * n > 0)
                print(f"    node {label}: gain(v) = ({b:.4f} * n_v {a:+.4f}) us per MB of node KV - {c['n_states']:.3f} us * n_v ; slope positive iff n_v >= {nmin}")
            for n in (4, 16, 64):
                L = min(candidates(c, n, hq, hk, fixed))
                assert gain(m, n, L, hq, hk, kind) >= fixed > gain(m, n, L - PAGE, hq, hk, kind)
                mb = L * bpt / 1e6
                print(f"      n_v={n:3d}: gain >= fixed cost once L_v >= {L:7d} tokens = {mb:6.1f} MB of node KV = {mb * (n - 1):6.1f} MB of redundant reads per layer")


if __name__ == "__main__":
    main()
