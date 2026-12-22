import argparse
import csv
import glob
import itertools
import json
import os
import re
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    args = parser.parse_args()
    runs = {}
    for path in sorted(glob.glob(os.path.join(args.folder, "outputs_*_*_*.json"))):
        name = re.fullmatch(r"outputs_(.+)_(\d+)_(\d+)\.json", os.path.basename(path))
        with open(path) as f:
            runs[name[2], name[1], name[3]] = json.load(f)
    writer = csv.writer(sys.stdout)
    writer.writerow(["seed", "build_a", "run_a", "build_b", "run_b", "requests", "equal"])
    for a, b in itertools.combinations(runs, 2):
        if a[0] == b[0]:
            equal = sum(x == y for x, y in zip(runs[a], runs[b]))
            writer.writerow([a[0], *a[1:], *b[1:], len(runs[a]), equal])


if __name__ == "__main__":
    main()
