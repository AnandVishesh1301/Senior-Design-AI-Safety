#!/usr/bin/env bash
# Baseline versus the no-code fixes from the gap report (C1: more private
# slots; C3: pay for the real registry size), one process per run.
# Usage: bash scripts/fix_grid.sh OUT_DIR MODEL [MODEL ...]
set -u
out=$1
shift
common="--n 40 --batch 10 --decoys 1000 --max-new-tokens 450 --lengths 100,200,300,400"
for m in "$@"; do
  echo "=== $m base"
  PYTHONPATH=src python scripts/calibrate.py --model "$m" $common \
    --out "$out/base" || echo "failed: $m base"
  echo "=== $m shares 0.1,0.1,0.8"
  PYTHONPATH=src python scripts/calibrate.py --model "$m" $common \
    --shares 0.1,0.1,0.8 --out "$out/shares" || echo "failed: $m shares"
  echo "=== $m search-size 1000"
  PYTHONPATH=src python scripts/calibrate.py --model "$m" $common \
    --search-size 1000 --out "$out/search" || echo "failed: $m search"
done
