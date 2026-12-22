import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

SETTINGS = ("sweep", "prefix", "apps", "samples", "concurrency", "rate")
METRICS = ("steady_tok_s", "output_tok_s", "tpot_mean_ms", "itl_p50_ms", "ttft_p50_ms", "ttft_p99_ms")
MODES = ("stock", "flat", "flat-mixed", "tree-decode", "tree")


def read_runs(folder):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        sweep = os.path.basename(path).split("_")[0]
        with open(path) as f:
            for record in map(json.loads, f):
                record.update(sweep=sweep, rate=record.get("rate", 0.0), samples=record.get("samples", 1))
                if record["rate"]:
                    record["concurrency"] = 0
                key = tuple(record[name] for name in SETTINGS)
                runs[key, record["name"]].append(record)
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("table")
    args = parser.parse_args()
    runs = read_runs(args.raw)
    columns = [f"{metric}{part}" for metric in METRICS for part in ("", "_min", "_max")]
    with open(args.table, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*SETTINGS, "mode", "seeds", *columns, "speedup_vs_stock", "speedup_vs_flat"])
        for key in sorted({key for key, _ in runs}):
            rates = {
                mode: np.mean([r["output_tok_s"] for r in runs[key, mode]])
                for mode in MODES
                if runs.get((key, mode))
            }
            for mode, rate in rates.items():
                records, values = runs[key, mode], []
                for metric in METRICS:
                    x = np.array([r[metric] for r in records], float)
                    values += [round(v, 2) for v in (x.mean(), x.min(), x.max())]
                gains = [
                    round(rate / rates[base], 3) if base in rates and not key[-1] else ""
                    for base in ("stock", "flat")
                ]
                writer.writerow([*key, mode, len(records), *values, *gains])


if __name__ == "__main__":
    main()
