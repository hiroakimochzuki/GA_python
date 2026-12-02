#!/bin/bash
# A* GA at 30 agents, run once end to end without parallelism (2026-12-01, user request).
# Same condition as the checks in bench/time_same_condition.py (check_astar_a10_s1, _a60_s1):
# GA seed 1, pop 100, 500 generations, --num_workers 1, single-threaded, pinned to CPU 2,
# a fresh fitness cache, nothing else of ours running. Compared with the replay estimate
# ASTAR_a30_s1 in bench/data/timing/summary.csv and with result_astar_ga/astar_a30_s1.
# Result: a line in bench/data/timing/ga_runs.csv; output result_timing/check_astar_a30_s1/
# Usage: nohup bash bench/run_astar_a30_single.sh > result_timing/run_astar_a30_single.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
name=check_astar_a30_s1; d=result_timing/$name; cpu=2
rm -rf $d; mkdir -p $d
echo "start $(date '+%F %T') load $(cut -d' ' -f1 /proc/loadavg)"
s0=$(date '+%F %T'); t0=$(date +%s.%N)
taskset -c $cpu $P run_ga.py --pop_size 100 --generations 500 --metric throughput \
  --solver ASTAR --num_agents 30 --seed 1 --num_workers 1 \
  --output_dir $d --cache_file $d/fitness_cache.json > $d.log 2>&1
rc=$?; t1=$(date +%s.%N)
printf "check,%s,%s,%s,%s,%.1f,%s\n" $name $cpu "$s0" "$(date '+%F %T')" $(echo "$t1 - $t0" | bc) $rc >> bench/data/timing/ga_runs.csv
echo "done $(date '+%F %T') rc=$rc"
