#!/bin/bash
# GA with independent A* as the fitness (2026-11-23): the same GA as the surrogate GAs
# and the RHCR GA (pop 100, 500 generations, random mutation, GA seeds 1-5), each layout
# scored by one RHCR run with --solver ASTAR (every agent follows its own shortest path,
# collisions ignored), 1000 steps, RHCR seed 0 = 1. The fitness cache is per run.
# After the GAs: true throughput (PBS, RHCR seeds 1-5, 1000 steps) of the checkpoint bests
# in bench/data/step4n/a{N}_astar, then bench/analyze_204060.py (A* vs RHCR GA vs mNfes / mNfesS).
# Usage: nohup bash bench/run_astar_ga.sh > result_astar_ga/pipeline.log 2>&1 &
#   AGENTS (env): fleet sizes (default "20 40 60"); workers per run 20:1, 40:2, 60:3 (A* time grows with N)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_astar_ga
AGENTS=${AGENTS:-"20 40 60"}
declare -A W=([10]=1 [20]=1 [30]=2 [40]=2 [50]=3 [60]=3)
mkdir -p $OUT
echo "start $(date '+%F %T')"
for N in $AGENTS; do
  for s in 1 2 3 4 5; do
    d=$OUT/astar_a${N}_s$s
    mkdir -p $d
    CUDA_VISIBLE_DEVICES="" $P run_ga.py --pop_size 100 --generations 500 --solver ASTAR --metric throughput \
      --num_agents $N --seed $s --num_workers ${W[$N]} --cache_file $d/fitness_cache.json --output_dir $d > $d.log 2>&1 &
  done
done
wait
echo "GAs done $(date '+%F %T')"

for N in $AGENTS; do
  D=bench/data/step4n/a${N}_astar
  CUDA_VISIBLE_DEVICES="" $P bench/analyze_step4.py layouts --out_dir $D --variants ASTAR_$N \
    --checkpoints 10 25 50 75 100 125 150 200 250 300 400 499 2>&1 | grep -v -iE "tensorflow|protobuf"
  CUDA_VISIBLE_DEVICES="" timeout 3h $P bench/build_benchmark.py evaluate --out_dir $D --agents $N --workers 26 > $D/evaluate.log 2>&1
  tail -n 1 $D/evaluate.log
done

$P bench/analyze_204060.py > bench/data/step4n/analyze_204060.log 2>&1
tail -n 2 bench/data/step4n/analyze_204060.log
echo "done $(date '+%F %T')"
