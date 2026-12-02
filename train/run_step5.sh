#!/bin/bash
# Step 5 / idea C: retrain Stage 2 with RHCR-labelled layouts from the GA's
# region (bench/data/ga_train: GA seeds 11-20, 30 agents, 5000 steps, RHCR seed 1).
# GA runs 19 and 20 are held out to measure accuracy inside the GA region.
# Same settings as Step 3 otherwise; compare with s3_huber / s3_listnet.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
T="$P train/train_stage2_rank.py train --device cpu --seed 0 --extra bench/data/ga_train --extra_holdout gadata_s(19|20)$"
run() { name=$1; shift; $T --name "$name" "$@" > "train/runs/$name.log" 2>&1 && echo "done $name $(date +%T)" || echo "FAILED $name $(date +%T)"; }
mkdir -p train/runs
run s5_huber     --loss huber   --epochs 60 &
run s5_listnet   --loss listnet --epochs 60 --local_frac 0.5 &
run s5_huber_x3  --loss huber   --epochs 60 --extra_repeat 3 &
# Fine-tune the Step 3 huber model instead of training from scratch
run s5_huber_ft  --loss huber   --epochs 15 --warmup_epochs 1 --lr 3e-4 --init_from train/runs/s3_huber/best.weights.h5 &
wait
echo "=== step5 training done $(date +%T) ==="
