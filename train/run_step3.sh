#!/bin/bash
# Step 3 (ranking loss) comparison, 2026-10-27. Two parallel streams on CPU
# (the GPU's cuDNN fails to initialize). Logs: train/runs/<name>.log
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
T="$P train/train_stage2_rank.py train --device cpu --epochs 60 --seed 0"
run() { name=$1; shift; $T --name "$name" "$@" > "train/runs/$name.log" 2>&1 && echo "done $name $(date +%T)" || echo "FAILED $name $(date +%T)"; }
mkdir -p train/runs
(
  run s3_huber        --loss huber   --local_frac 0
  run s3_ranknet      --loss ranknet --local_frac 0.5
  run s3_toprank_rand --loss toprank --local_frac 0
  run s3_hybrid       --loss hybrid  --local_frac 0.5
) &
(
  run s3_huber_local  --loss huber   --local_frac 0.5
  run s3_toprank      --loss toprank --local_frac 0.5
  run s3_listnet      --loss listnet --local_frac 0.5
) &
wait
echo "=== step3 all done $(date) ==="
