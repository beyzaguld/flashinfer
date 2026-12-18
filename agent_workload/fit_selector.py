"""
Fit the cost model on the training measurements and evaluate the plan selector.

Training set : grids A, B, C (controlled trees, GQA-4/MHA/GQA-8) + Ttrain (random agent traces, seeds 0-99)
Test set     : Ttest (random agent traces, seeds 100-299, GQA-4) and TMHA (seeds 300-359, MHA)

Steps
 1. regenerate every workload from its config (deterministic), map every measured decode variant to
    its plan (M, kind), compute plan features (costmodel.plan_features)
 2. fit the cost model (NNLS, relative error) on the training rows
 3. prediction accuracy on the test rows (MAPE, Spearman per trace)
 4. selection: per test trace, the selector's greedy plan (M*, kind*) is written to
    results/agent/selector_plans.json for a confirmation GPU run (bench_agent.py --grid SEL);
    in addition a "candidate-restricted" evaluation picks argmin predicted among the measured plans.
Outputs: results/agent/costmodel.json, results/agent/model_eval.csv, selector_plans.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import costmodel as CM  # noqa
import workload as W  # noqa

HEADS = {"GQA4": (32, 8), "MHA": (32, 32), "GQA8": (16, 2)}
CFG_COLS = ["grid", "gen", "T", "r", "bs", "depth", "b", "dist", "heads", "seed", "qo", "P", "n", "G", "suffix_mean"]


def load(resdir, pattern="grid*.csv"):
    fs = [f for f in glob.glob(os.path.join(resdir, pattern)) if "smoke" not in f]
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for c in CFG_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df["cfg"] = ["|".join(map(str, t)) for t in df[CFG_COLS].itertuples(index=False)]
    return df


def variant_plan(name, combo, wl):
    """Map a measured variant to (M, kind) for P-backend fa2 plans; None if not modelled."""
    all_nodes = [n.id for n in wl.nodes]
    if name == "FI-flat-cc":
        return [], "cc"
    if name == "FI-flat-tc":
        return [], "tc"
    if name.startswith("OURS-all-fa2-"):
        return all_nodes, name.split("-")[-1]
    if not isinstance(combo, str) or not combo.startswith("fa2"):
        return None
    kind = combo.split("-")[1]
    if name.startswith("OURS-lev"):
        S = set(int(ch) for ch in name[len("OURS-lev"):])
        return [n.id for n in wl.nodes if n.depth in S], kind
    if name.startswith("OURS-tau"):
        return W.node_threshold_set(wl, int(name[len("OURS-tau"):])), kind
    if name.startswith("SEL"):
        return None
    return None


def featurize(df):
    rows = []
    wl_cache = {}
    for cfg, g in df.groupby("cfg"):
        c = g.iloc[0].to_dict()
        if not pd.isna(c.get("qo")) and int(c["qo"]) > 1:
            continue  # append mode not modelled
        wl = W.make_workload(c)
        st = wl.stats()
        assert st["total_tok_logical"] == c["w_total_tok_logical"], (cfg, st["total_tok_logical"], c["w_total_tok_logical"])
        hq, hk = HEADS[c["heads"]]
        wl_cache[cfg] = wl
        for _, r in g.iterrows():
            if not r["ok"]:
                continue
            p = variant_plan(r["variant"], r.get("combo"), wl)
            if p is None:
                continue
            M, kind = p
            f = CM.plan_features(wl, M, hq, hk)
            f.update(cfg=cfg, grid=c["grid"], heads=c["heads"], variant=r["variant"], kind=kind,
                     time_us=r["kernel_us"], graph_us=r["graph_us"], plan_us=r["plan_us"], nM=len(M))
            rows.append(f)
    return pd.DataFrame(rows), wl_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(HERE, "..", "results", "agent"))
    a = ap.parse_args()
    df = load(a.res)
    df = df[~df["grid"].isin(["P", "SEL"])]  # SEL = confirmation run, never used for fitting
    feats, wls = featurize(df)
    seeds = df.groupby("cfg")["seed"].first()
    feats["seed"] = feats["cfg"].map(seeds)
    is_trace = feats["grid"] == "T"
    train = feats[(~is_trace) | (feats["seed"] < 100)]
    test = feats[is_trace & (feats["seed"] >= 100)]
    print(f"train rows {len(train)} ({train.cfg.nunique()} cfgs), test rows {len(test)} ({test.cfg.nunique()} cfgs)")
    # model trained on the controlled grids only (no random traces at all): generalization check
    model_g = CM.fit(feats[~is_trace].to_dict("records"))
    open(os.path.join(a.res, "costmodel_grids.json"), "w").write(model_g.to_json())
    pg = np.array([model_g.predict(r, r["kind"]) for r in test.to_dict("records")])
    ape_g = np.abs(pg - test["time_us"].values) / test["time_us"].values
    print(f"grids-only model on test traces: MAPE {ape_g.mean() * 100:.1f}%  median {np.median(ape_g) * 100:.1f}%")
    model = CM.fit(train.to_dict("records"))
    open(os.path.join(a.res, "costmodel.json"), "w").write(model.to_json())
    pd.DataFrame([dict(model=m, kind=k, **mm.per_unit(k)) for m, mm in (("costmodel", model), ("costmodel_grids", model_g))
                  for k in ("cc", "tc")]).to_csv(os.path.join(a.res, "costmodel_coefficients.csv"), index=False)
    for k in ("cc", "tc"):
        print(k, {n: round(v, 4) for n, v in model.per_unit(k).items()})

    def pred(d):
        return np.array([model.predict(r, r["kind"]) for r in d.to_dict("records")])
    out = []
    for nm, d in (("train", train), ("test", test)):
        p = pred(d)
        ape = np.abs(p - d["time_us"].values) / d["time_us"].values
        print(f"{nm}: MAPE {ape.mean() * 100:.1f}%  median APE {np.median(ape) * 100:.1f}%  p90 {np.percentile(ape, 90) * 100:.1f}%")
        dd = d.copy()
        dd["pred_us"] = p
        dd["set"] = nm
        out.append(dd)
    ev = pd.concat(out)
    ev.to_csv(os.path.join(a.res, "model_eval.csv"), index=False)

    # selector plans for every trace config (train and test) -> confirmation run
    plans = {}
    for cfg, wl in wls.items():
        c = df[df.cfg == cfg].iloc[0]
        if c["grid"] != "T":
            continue
        hq, hk = HEADS[c["heads"]]
        M, kind, t = CM.select(model, wl, hq, hk)
        plans[str(int(c["seed"])) + "|" + c["heads"]] = dict(M=[int(x) for x in M], kind=kind, pred_us=t,
                                                              seed=int(c["seed"]), heads=c["heads"])
    json.dump(plans, open(os.path.join(a.res, "selector_plans.json"), "w"), indent=0)
    print("wrote", len(plans), "selector plans")


if __name__ == "__main__":
    main()
