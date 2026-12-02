#!/bin/bash
# Step 4 / idea B: heatmap-guided mutation. Same GA settings as
# result_step2/sur30_s* (which serve as B0 = random mutation): surrogate
# (filtered, 30 agents), pop 100, 500 generations, GA seeds 1-5, no cache.
# One wave of 5 runs per variant, like the B0 runs, so wall-clock times compare.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_step4
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput"
mkdir -p $OUT
for m in B1 B2 B2r; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --mutation $m --seed $s --output_dir $OUT/${m}_s$s > $OUT/${m}_s$s.log 2>&1 &
  done
  wait
  echo "$m done $(date +%T)"
done
echo "=== step4 GA all done ==="
