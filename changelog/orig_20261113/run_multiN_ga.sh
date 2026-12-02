#!/bin/bash
# Multi-N surrogate in the GA: same GA as B0 (result_step2/sur30_s*: pop 100,
# 500 generations, random mutation, GA seeds 1-5) with Stage 2 = mN_cond, which
# takes the number of agents as an input. The objective is the predicted
# throughput at --num_agents 10, 30 or 50. 15 runs in parallel.
# Usage: bash bench/run_multiN_ga.sh [MODEL_NAME [TAG [HEATMAP_NAME]]]  (default: mN_cond, mN, filtered)
#   e.g. bash bench/run_multiN_ga.sh mN2_cond mN2  -> result_multiN/mN2_a{N}_s*
#   HEATMAP_NAME: Stage 1 model/<name>_heatmap_predictor.keras (e.g. s1N, which takes N)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_multiN
MODEL=${1:-mN_cond}
TAG=${2:-mN}
HEATMAP=${3:-filtered}
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --solver PBS --metric throughput --throughput_model model/${MODEL}_throughput_predictor.keras --heatmap_model model/${HEATMAP}_heatmap_predictor.keras"
mkdir -p $OUT
for n in 10 30 50; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --num_agents $n --seed $s --output_dir $OUT/${TAG}_a${n}_s$s > $OUT/${TAG}_a${n}_s$s.log 2>&1 &
  done
done
wait
echo "=== multiN GA runs ($MODEL) done $(date +%T) ==="
