#!/bin/bash
# Pilot: Stage 2 with the number of agents as an input (train/train_stage2_multiN.py).
# Data: bench/data/ga_train (2,000 GA-region layouts, RHCR seed 1, 1000 steps) at
# N = 10, 30, 50; GA runs 19 and 20 held out. All start from s5_huber_ft.
#   mN_cond      one model for N = 10, 30, 50
#   mN_only{N}   specialists trained on one N (same data, same code), for comparison
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
run() { name=$1; shift; $P train/train_stage2_multiN.py --name "$name" "$@" > "train/runs/$name.log" 2>&1 && echo "done $name $(date +%T)" || echo "FAILED $name $(date +%T)"; }
mkdir -p train/runs
run mN_cond   --agents 10 30 50 &
run mN_only10 --agents 10 &
run mN_only30 --agents 30 &
run mN_only50 --agents 50 &
wait
echo "=== multiN training done $(date +%T) ==="
