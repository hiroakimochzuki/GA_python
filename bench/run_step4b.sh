#!/bin/bash
# Step 4b: B2 / B2r with the mutation strength matched to B0.
# B0 rejects children whose random moves collide, so an accepted B0 child has
# 2.17 facilities moved on average; B2/B2r only propose collision-free moves
# and move 4.0 at pm_pose 0.3. pm_pose 0.16 gives 2.20 (measured on benchmark
# G layouts, 2026-10-28). Otherwise the same as bench/run_step4.sh.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_step4
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput --pm_pose 0.16"
mkdir -p $OUT
for m in B2 B2r; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --mutation $m --seed $s --output_dir $OUT/${m}m_s$s > $OUT/${m}m_s$s.log 2>&1 &
  done
  wait
  echo "${m}m done $(date +%T)"
done
echo "=== step4b GA all done ==="
