#!/bin/bash
# Step 2 / A2: GA with the classical FLP objective vs GA with the CNN surrogate
# (30 agents). Same GA settings and GA seeds; the best layouts are then
# re-evaluated with RHCR (PBS, 1000 steps, seeds 1-5) at 10/30/50 agents
# through bench/build_benchmark.py evaluate (bench/data/a2).
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_step2
COMMON="--pop_size 100 --generations 500 --disable_cache"
mkdir -p $OUT
for s in 1 2 3 4 5; do
  $P run_ga.py $COMMON --metric flow_cost --seed $s --output_dir $OUT/flp_s$s > $OUT/flp_s$s.log 2>&1 &
done
wait
echo "flp GA done $(date +%T)"
for s in 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --metric throughput --use_surrogate --num_agents 30 \
    --solver PBS --seed $s --output_dir $OUT/sur30_s$s > $OUT/sur30_s$s.log 2>&1 &
done
wait
echo "surrogate GA done $(date +%T)"
echo "=== step2 GA all done ==="
