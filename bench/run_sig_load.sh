#!/bin/bash
# Does the sigmoid surrogate GA's time depend on what else runs? (2026-11-30, user request)
# The same job every time: mNfesS (mNf_etaS_s1N + s1N), 30 agents, GA seed 1, pop 100, 500 generations,
# one single-threaded process pinned to one physical core (same seed -> the same search, so only the
# load differs). Conditions (CPUs 2-13 = physical cores; hyper-thread siblings 16-27 left idle):
#   A  alone on CPU 2, nothing else                              x3 (one after another)
#   B  12 copies on CPUs 2-13 at once                            x2 rounds (24 runs)
#   C  1 copy on CPU 2 + RHCR replay (lifelong, PBS) on 3-13     x3
#   D  6 copies on CPUs 2-7 + RHCR replay on 8-13                x1 round (6 runs)
# RHCR replay = bench/time_same_condition.py worker on the chunks of bench/data/timing/full_RHCR_a30_s1
# (30-agent RHCR GA layouts, ~5 min per chunk). Result: bench/data/timing/sigload.csv
# Usage: nohup bash bench/run_sig_load.sh > result_timing/run_sig_load.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
OUT=result_timing/sigload
CSV=bench/data/timing/sigload.csv
CH=bench/data/timing/full_RHCR_a30_s1/chunks
FT=$OUT/filler
mkdir -p $OUT $FT
[ -f $CSV ] || echo "condition,round,name,cpu,start,end,seconds,returncode,load_before" > $CSV
SIG="--pop_size 100 --generations 500 --metric throughput --disable_cache --use_surrogate --solver PBS \
  --throughput_model model/mNf_etaS_s1N_throughput_predictor.keras --heatmap_model model/s1N_heatmap_predictor.keras \
  --num_agents 30 --seed 1 --num_workers 1"

sig() {  # sig COND ROUND CPU
  local name=$1_r$2_cpu$3 d=$OUT/$1_r$2_cpu$3 l=$(cut -d' ' -f1 /proc/loadavg)
  local s0=$(date '+%F %T') t0=$(date +%s.%N)
  taskset -c $3 $P run_ga.py $SIG --output_dir $d > $d.log 2>&1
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
with_fillers() {  # with_fillers "CPUS" command...: run the command while fillers occupy CPUS
  local cpus=$1; shift
  rm -f $FT/stop
  for c in $cpus; do filler $c & done
  sleep 30   # let the fillers start
  "$@"
  touch $FT/stop; wait   # fillers finish their current chunk
}
roundB() { for c in 2 3 4 5 6 7 8 9 10 11 12 13; do sig B $1 $c & done; wait; }
roundD() { for c in 2 3 4 5 6 7; do sig D 1 $c & done; wait; }

echo "A $(date '+%F %T')"; for r in 1 2 3; do sig A $r 2; done
echo "B $(date '+%F %T')"; for r in 1 2; do roundB $r; done
echo "C $(date '+%F %T')"; for r in 1 2 3; do with_fillers "3 4 5 6 7 8 9 10 11 12 13" sig C $r 2; done
echo "D $(date '+%F %T')"; with_fillers "8 9 10 11 12 13" roundD
echo "done $(date '+%F %T')"
