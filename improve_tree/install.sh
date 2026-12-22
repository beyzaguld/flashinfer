#!/bin/bash
set -euo pipefail
ROOT=${ROOT:-/gpfs/projects/etur76/flashinfer-repro}
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${1:-$HERE/build}
mkdir -p "$DEST"
unzip -qo "$ROOT/wheels_sglang/sglang-0.3.4-py3-none-any.whl" "sglang/*" -d "$DEST"
patch -d "$DEST" -p1 -s < "$HERE/sglang034.patch"
cp -R "$HERE/overlay/." "$DEST/sglang/srt/"
ATTENTION="$DEST/sglang/srt/layers/attention"
g++ -std=c++17 -O3 -shared -fPIC -o "$ATTENTION/tree_planner.so" "$ATTENTION/tree_planner.cpp"
echo "installed in $DEST"
