#!/bin/bash
# Does the A* GA's time depend on what else runs? (2026-11-30, user request; same design as
# bench/run_sig_load.sh, started after it). The same job every time: A* GA (RHCR --solver ASTAR),
# 10 agents, GA seed 1, pop 100, 500 generations, 1 worker, a fresh fitness cache per run (as in
# result_astar_ga), one single-threaded process pinned to one physical core. ~2.5 h per run.
#   A  alone on CPU 2                                            x3 (one after another)
#   B  12 copies on CPUs 2-13 at once                            x2 rounds (24 runs)
#   C  1 copy on CPU 2 + RHCR replay (lifelong, PBS) on 3-13     x3
#   D  6 copies on CPUs 2-7 + RHCR replay on 8-13                x1 round (6 runs)
# Result: bench/data/timing/astarload.csv; GA output result_timing/astarload/
# Usage: nohup bash bench/run_astar_load.sh > result_timing/run_astar_load.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
echo "waiting for bench/run_sig_load.sh $(date '+%F %T')"
while pgrep -f "bash bench/run_sig_loa[d].sh" >/dev/null; do sleep 60; done
OUT=result_timing/astarload
CSV=bench/data/timing/astarload.csv
CH=bench/data/timing/full_RHCR_a30_s1/chunks
FT=$OUT/filler
mkdir -p $OUT $FT
[ -f $CSV ] || echo "condition,round,name,cpu,start,end,seconds,returncode,load_before" > $CSV
JOB="--pop_size 100 --generations 500 --metric throughput --solver ASTAR --num_agents 10 --seed 1 --num_workers 1"

job() {  # job COND ROUND CPU
  local name=$1_r$2_cpu$3 d=$OUT/$1_r$2_cpu$3 l=$(cut -d' ' -f1 /proc/loadavg)
  rm -rf $d; mkdir -p $d
  local s0=$(date '+%F %T') t0=$(date +%s.%N)
  taskset -c $3 $P run_ga.py $JOB --cache_file $d/fitness_cache.json --output_dir $d > $d.log 2>&1
  local rc=$? t1=$(date +%s.%N)
  echo "$1,$2,$name,$3,$s0,$(date '+%F %T'),$(echo "$t1 - $t0" | bc),$rc,$l" >> $CSV
}
filler() {  # filler CPU: replay RHCR chunks until $FT/stop exists
  local i=$(( ($1 * 97) % 1000 ))
  while [ ! -f $FT/stop ]; do
    c=$(printf "$CH/c%04d.json" $i)
    taskset -c $1 $P bench/time_same_condition.py worker --chunk $c --out $FT/f$1.jsonl --tmp $FT/tmp > /dev/null 2>&1
    i=$(( (i + 1) % 1000 ))
  done
}
with_fillers() {
  local cpus=$1; shift
  rm -f $FT/stop
  for c in $cpus; do filler $c & done
  sleep 30
  "$@"
  touch $FT/stop; wait
}
roundB() { for c in 2 3 4 5 6 7 8 9 10 11 12 13; do job B $1 $c & done; wait; }
roundD() {  # wait only for the 6 jobs: a bare `wait` would also wait for the fillers (deadlock, 11/30)
  local pids=""; for c in 2 3 4 5 6 7; do job D 1 $c & pids="$pids $!"; done; wait $pids; }

echo "A $(date '+%F %T')"; for r in 1 2 3; do job A $r 2; done
echo "B $(date '+%F %T')"; for r in 1 2; do roundB $r; done
echo "C $(date '+%F %T')"; for r in 1 2 3; do with_fillers "3 4 5 6 7 8 9 10 11 12 13" job C $r 2; done
echo "D $(date '+%F %T')"; with_fillers "8 9 10 11 12 13" roundD
echo "done $(date '+%F %T')"
