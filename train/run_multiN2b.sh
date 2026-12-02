#!/bin/bash
# mN2_cond lost ~0.05 Kendall tau at N=30 on the v1 GA-best layouts against the
# 30-agent-only model trained on the same data (mN2_only30). Here N also
# modulates the CNN features (--film, zero-initialized FiLM after each conv block),
# so the shared conv features need not serve all N the same way.
# Same data, split and start (s5_huber_ft) as mN2_cond.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
D="--data bench/data/ga_train bench/data/trainset"
mkdir -p train/runs
CUDA_VISIBLE_DEVICES="" $P train/train_stage2_multiN.py --name mN2_film $D --agents 10 30 50 --epochs 40 --film \
  > train/runs/mN2_film.log 2>&1 && echo "done mN2_film $(date +%T)" || echo "FAILED mN2_film $(date +%T)"
