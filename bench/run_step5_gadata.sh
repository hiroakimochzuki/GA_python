#!/bin/bash
# Step 5 / idea C: collect layouts from the GA's region as extra training data.
# Same GA as B0 (result_step2/sur30_s*: surrogate filtered, 30 agents, pop 100,
# 500 generations, random mutation) but with new GA seeds 11-20, so the layouts
# are independent of the benchmark (its G layouts come from runs with seeds 0-5).
# Every 5 generations the 20 best distinct individuals go to population_log.csv.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_step5
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput --dump_population_every 5 --dump_top 20"
mkdir -p $OUT
for s in 11 12 13 14 15 16 17 18 19 20; do
  CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --seed $s --output_dir $OUT/gadata_s$s > $OUT/gadata_s$s.log 2>&1 &
done
wait
echo "=== step5 GA data runs done $(date +%T) ==="
