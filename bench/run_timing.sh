#!/bin/bash
# Compute time of the A* GA, RHCR GA and sigmoid GA under one condition (2026-11-24),
# see bench/time_same_condition.py.
#   1. RHCR GA at 30 agents, GA seed 1, again with a fitness cache (the original 30-agent runs
#      have none): result_timing/rhcr_a30_s1, 24 workers (its elapsed time is not used)
#   2. plan / run (1 single-threaded process per physical core, CPUs 2-13) / summarize
# Usage: nohup bash bench/run_timing.sh > result_timing/run_timing.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
mkdir -p result_timing
d=result_timing/rhcr_a30_s1
if ! grep -q finished_at $d/run_config.json 2>/dev/null; then
  echo "RHCR GA a30 s1 start $(date '+%F %T')"
  mkdir -p $d
  CUDA_VISIBLE_DEVICES="" $P run_ga.py --pop_size 100 --generations 500 --solver PBS --metric throughput \
    --num_agents 30 --seed 1 --num_workers 24 --cache_file $d/fitness_cache.json --output_dir $d > $d.log 2>&1
fi
echo "plan $(date '+%F %T')"
$P bench/time_same_condition.py plan
echo "run $(date '+%F %T')"
$P bench/time_same_condition.py run
$P bench/time_same_condition.py summarize 2>&1 | grep -v -iE "tensorflow|protobuf"
echo "done $(date '+%F %T')"
