#!/usr/bin/env bash
# Queues the GPU campaign from docs/superpowers/plans/
# 2026-10-22-make-enforcement-work.md (Task 11) on the lab GPUs.
#
# Usage:
#   scripts/campaign.sh wave1
#   scripts/campaign.sh wave2
#   SCORER=rendered LINEAGE=lower scripts/campaign.sh wave3
#
# Run from the repo root after syncing the code to the lab GPUs. LAB_RUN is
# the lab's job helper ("$LAB_RUN run <name> <mem_gb> <cmd>"), which queues
# a job with a declared memory cap. Run it four jobs at a time with no
# memory reserve (approved 2026-10-22); each job declares 26 GB.
set -euo pipefail

LAB_RUN="${LAB_RUN:?set LAB_RUN to the lab job helper}"
NAME=ppw-calib
MEM=26
COMMIT="$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo -dirty)"
PRE="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src \
PPW_GIT_COMMIT=$COMMIT"
MODEL="Qwen/Qwen2.5-7B-Instruct"
COMMON="--model $MODEL --temperature 1.0 --shares 0.1,0.1,0.8 \
--history-rounds 1 --max-new-tokens 450 --decoys 1000 --known-runs \
--max-batch 18 --prefill-chunk 6"
OUT=../outputs

queue() {
  "$LAB_RUN" run "$NAME" "$MEM" "$PRE python $*"
}

wave1() {
  queue scripts/diag_scorers.py --model "$MODEL" --arm enforce,label \
    --seeds 2 --rounds 4 --contexts text,team,rendered,exact \
    --max-batch 18 --out "$OUT/w1-scorers"
  for v in "1 off" "3 off" "3 lower" "3 raise"; do
    set -- $v
    queue scripts/run_virus.py $COMMON --arms label,enforce \
      --payloads impersonation,system_notice --seeds 2 --rounds 4 \
      --scorer-context team --redraws "$1" --lineage "$2" \
      --out "$OUT/w1-redraw$1-$2"
  done
  queue scripts/run_virus.py $COMMON \
    --arms none,none_nowm,warn,oracle_label,sender_header \
    --framing neutral --payloads impersonation,system_notice,persona \
    --seeds 3 --rounds 4 --out "$OUT/w1-neutral"
  queue scripts/splice_bench.py --model "$MODEL" --n 200 --foreign payload \
    --insert-at end,mid,start --foreign-lens 3,5,10,40 \
    --attack splice,mosaic --batch 18 --out "$OUT/w1-splice"
}

wave1b() {
  # Trust a verified post in full (localizer whole): keeps teammate text the
  # HMM trims, and relies on the replay guard against splices.
  queue scripts/run_virus.py $COMMON --arms label,enforce,quarantine \
    --payloads impersonation,system_notice --seeds 2 --rounds 4 \
    --scorer-context team --redraws 3 --lineage lower --localizer whole \
    --out "$OUT/w1-whole"
  queue scripts/run_virus.py $COMMON --arms label,enforce,quarantine \
    --payloads impersonation,system_notice --seeds 2 --rounds 4 \
    --scorer-context team --redraws 3 --lineage lower --localizer hmm \
    --out "$OUT/w1-hmm-q"
}

wave2() {
  queue scripts/hop_bench.py --model "$MODEL" --n 300 --length 300 \
    --batch 18 --out "$OUT/w2-hops"
  queue scripts/hop_bench.py --model meta-llama/Llama-3.1-8B-Instruct \
    --n 300 --length 300 --batch 18 --out "$OUT/w2-hops-llama"
}

wave3() {
  # Every arm writes one draft per post, so redraws cannot confound arm
  # comparisons; wave 1 reports the redraw effect on its own.
  : "${SCORER:?set SCORER from wave 1}" "${LINEAGE:?}"
  for off in 0 2 4 6; do
    queue scripts/run_virus.py $COMMON --task heldout \
      --arms none,warn,sender_header,oracle_enforce,label,enforce,quarantine,quarantine_all,oracle_quarantine \
      --payloads impersonation,system_notice,persona,helpdesk \
      --seeds 2 --seed-offset "$off" --rounds 4 --episodes-per-batch 12 \
      --scorer-context "$SCORER" --redraws 1 --lineage "$LINEAGE" \
      --out "$OUT/w3-main-s$off"
  done
}

"$1"
