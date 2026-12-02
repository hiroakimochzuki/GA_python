#!/bin/bash
# Multi-N surrogate in the GA: same GA as B0 (result_step2/sur30_s*: pop 100,
# 500 generations, random mutation, GA seeds 1-5) with Stage 2 = mN_cond, which
# takes the number of agents as an input. The objective is the predicted
# throughput at --num_agents 10, 30 or 50. 15 runs in parallel.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_multiN
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --solver PBS --metric throughput --throughput_model model/mN_cond_throughput_predictor.keras"
mkdir -p $OUT
for n in 10 30 50; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --num_agents $n --seed $s --output_dir $OUT/mN_a${n}_s$s > $OUT/mN_a${n}_s$s.log 2>&1 &
  done
done
wait
echo "=== multiN GA runs done $(date +%T) ==="
