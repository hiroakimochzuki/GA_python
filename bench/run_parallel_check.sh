#!/bin/bash
# GA time with all cores of this PC (2026-12-02, user request: the same-condition times are for
# 1 physical core; how long do the A* / RHCR GAs take on the whole i9-10940X?).
# One GA at a time, --num_workers W (14 = physical cores, 28 = logical CPUs), no CPU pinning,
# nothing else running. Used to check bench/time_parallel.py (simulated W-worker time from the caches).
# Results: bench/data/timing/ga_runs.csv (kind "par"), outputs result_timing/par{W}_{astar|rhcr}_a{N}_s1
# Usage: nohup bash bench/run_parallel_check.sh > result_timing/run_parallel_check.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
job() {  # job SOLVER N W
  local solver=$1 n=$2 w=$3 tag; tag=$(echo "$1" | tr A-Z a-z | sed 's/pbs/rhcr/')
  local name=par${w}_${tag}_a${n}_s1 d; d=result_timing/par${w}_${tag}_a${n}_s1
  rm -rf $d; mkdir -p $d
  local t0; t0=$(date +%s.%N); local start; start=$(date '+%F %T')
  echo "start $name $start load $(cut -d' ' -f1 /proc/loadavg)"
  $P run_ga.py --pop_size 100 --generations 500 --metric throughput --solver $solver --num_agents $n \
    --seed 1 --num_workers $w --output_dir $d --cache_file $d/fitness_cache.json > $d.log 2>&1
  local rc=$?
  printf "par,%s,all,%s,%s,%.1f,%s\n" $name "$start" "$(date '+%F %T')" \
    "$(echo "$(date +%s.%N) - $t0" | bc)" $rc >> bench/data/timing/ga_runs.csv
  echo "done  $name $(date '+%F %T') rc=$rc"
}
job ASTAR 30 14
job PBS 10 14
job ASTAR 30 28
job PBS 10 28
echo "all done $(date '+%F %T')"
