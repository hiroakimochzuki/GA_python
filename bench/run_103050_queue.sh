#!/bin/bash
# 10/30/50-agent part of the A* GA comparison (2026-11-23, user request). Runs after the
# 20/40/60 A* pipeline (bench/run_astar_ga.sh) so that the GAs do not share CPUs (the
# elapsed time is part of the comparison):
#   1. sigmoid proposal GA (mNf_etaS_s1N + s1N, = mNfesS) at 10/30/50, GA seeds 1-5,
#      then its true throughput in bench/data/step4n/a{N}_sig (PBS, RHCR seeds 1-5, 1000 steps)
#   2. A* GA at 10/30/50 (AGENTS="10 30 50" bench/run_astar_ga.sh)
# RHCR GA and mNfes at 10/30/50 are already evaluated in bench/data/step4/results.csv.
# Usage: nohup bash bench/run_103050_queue.sh > result_astar_ga/queue_103050.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
echo "waiting for the 20/40/60 A* pipeline $(date '+%F %T')"
while pgrep -f "bash bench/run_astar_[g]a.sh" >/dev/null; do sleep 60; done
echo "sigmoid GA 10/30/50 start $(date '+%F %T')"
AGENTS="10 30 50" bash bench/run_multiN_ga.sh mNf_etaS_s1N mNfesS s1N
for N in 10 30 50; do
  D=bench/data/step4n/a${N}_sig
  CUDA_VISIBLE_DEVICES="" $P bench/analyze_step4.py layouts --out_dir $D --variants mNfesS_$N 2>&1 | grep -v -iE "tensorflow|protobuf"
  CUDA_VISIBLE_DEVICES="" timeout 3h $P bench/build_benchmark.py evaluate --out_dir $D --agents $N --workers 26 > $D/evaluate.log 2>&1
  tail -n 1 $D/evaluate.log
done
echo "A* GA 10/30/50 start $(date '+%F %T')"
AGENTS="10 30 50" bash bench/run_astar_ga.sh > result_astar_ga/pipeline_103050.log 2>&1
tail -n 3 result_astar_ga/pipeline_103050.log
echo "done $(date '+%F %T')"
