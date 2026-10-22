#!/usr/bin/env bash
# Entropy check and a small calibration for each model given, one process
# per model so memory is released between them.
# Usage: bash scripts/sweep.sh OUT_DIR MODEL [MODEL ...]
set -u
out=$1
shift
for m in "$@"; do  # EXTRA env var: extra flags for both scripts
  echo "=== $m"
  PYTHONPATH=src:scripts python scripts/diag_entropy.py --model "$m" --n 10 ${EXTRA:-} \
    || echo "diag failed: $m"
  PYTHONPATH=src python scripts/calibrate.py --model "$m" --n 20 --batch 10 \
    --decoys 200 --lengths 100,150,200,300 --out "$out" ${EXTRA:-} \
    || echo "calibrate failed: $m"
done
