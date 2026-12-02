#!/bin/bash
# Check of the same-condition time estimate at 30 agents (2026-11-25, user request), see
# bench/time_same_condition.py. Estimate for RHCR GA a30 s1: 87.9 h on one core (240 replays).
#   (1) every one of its 43,881 unique evaluations replayed on CPUs 3-13 (11 single-threaded
#       processes) -> bench/data/timing/full_RHCR_a30_s1/, compared by full_check
#   (2) the whole GA run again on CPU 2 with 1 worker (result_timing/check_rhcr_a30_s1,
#       ~88 h; same seed -> same search as result_timing/rhcr_a30_s1)
# Usage: nohup bash bench/run_check30.sh > result_timing/run_check30.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
T=bench/time_same_condition.py
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
d=result_timing/check_rhcr_a30_s1
(
  t0=$(date +%s); s0=$(date '+%F %T'); mkdir -p $d
  taskset -c 2 $P run_ga.py --pop_size 100 --generations 500 --metric throughput --solver PBS --num_agents 30 --seed 1 \
    --num_workers 1 --output_dir $d --cache_file $d/fitness_cache.json > $d.log 2>&1
  rc=$?; t1=$(date +%s)
  echo "check,check_rhcr_a30_s1,2,$s0,$(date '+%F %T'),$((t1 - t0)),$rc" >> bench/data/timing/ga_runs.csv
  echo "full GA run done $(date '+%F %T') rc=$rc $((t1 - t0)) s"
) &
echo "replay all evaluations $(date '+%F %T')"
$P $T full_plan --run RHCR_a30_s1
$P $T full_run --run RHCR_a30_s1 --cpus 3,4,5,6,7,8,9,10,11,12,13
$P $T full_check --run RHCR_a30_s1 2>&1 | grep -v -iE "tensorflow|protobuf"
wait
$P $T full_check --run RHCR_a30_s1 2>&1 | grep -v -iE "tensorflow|protobuf"
echo "done $(date '+%F %T')"
