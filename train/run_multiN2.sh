#!/bin/bash
# Multi-N Stage 2 with more data: the CNN training layouts (bench/data/trainset,
# 10,013 layouts, RHCR on their original .grid files) + GA region (bench/data/ga_train),
# both at N = 10, 30, 50, 1000 steps, RHCR seed 1. Validation: the notebook's split
# (D_val) and GA runs 19-20.
#   mN2_cond          init from s5_huber_ft (like the pilot mN_cond)
#   mN2_cond_scratch  from scratch, 60 epochs
#   mN2_only30        30 agents only (same data), to see what N=10/50 cost at N=30
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
D="--data bench/data/ga_train bench/data/trainset"
run() { name=$1; shift; $P train/train_stage2_multiN.py --name "$name" $D "$@" > "train/runs/$name.log" 2>&1 && echo "done $name $(date +%T)" || echo "FAILED $name $(date +%T)"; }
mkdir -p train/runs
run mN2_cond         --agents 10 30 50 --epochs 40 &
run mN2_cond_scratch --agents 10 30 50 --epochs 60 --lr 1e-3 --warmup_epochs 3 --init_from_model "" &
run mN2_only30       --agents 30 --epochs 40 &
wait
echo "=== multiN2 training done $(date +%T) ==="
