#!/bin/bash
# eta target (2026-11-07): Stage 2 learns throughput / free-flow bound
# (30 / mean Induct-Eject distance) instead of throughput, so GA layouts above
# the training labels stay inside the training range. Same settings as the
# throughput models it is compared with:
#   eta_huber    <-> s3_huber     (training layouts only)
#   eta_s5_huber <-> s5_huber     (+ bench/data/ga_train, from scratch)
#   eta_huber_ft <-> s5_huber_ft  (eta_huber fine-tuned with ga_train)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
T="$P train/train_stage2_rank.py train --device cpu --seed 0 --loss huber --target eta"
EXTRA="--extra bench/data/ga_train --extra_holdout gadata_s(19|20)$"
run() { name=$1; shift; $T --name "$name" "$@" > "train/runs/$name.log" 2>&1 && echo "done $name $(date +%T)" || echo "FAILED $name $(date +%T)"; }
mkdir -p train/runs
run eta_s5_huber --epochs 60 $EXTRA &
run eta_huber --epochs 60 && \
  run eta_huber_ft --epochs 15 --warmup_epochs 1 --lr 3e-4 --init_from train/runs/eta_huber/best.weights.h5 $EXTRA
wait
echo "=== eta training done $(date +%T) ==="
