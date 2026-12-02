#!/bin/bash
# GA with RHCR itself as the fitness (2026-11-09): the same GA as B0 and the
# surrogate GAs (pop 100, 500 generations, random mutation), each layout scored
# by one RHCR run (PBS, 1000 steps, RHCR seed 0 = 1), as the existing 30-agent
# runs result/out_pbs100_a30_seed*. The fitness cache is per run (the shared
# fitness_cache.json key has no agent count).
# Usage: bash bench/run_rhcr_ga.sh N_AGENTS [WORKERS_PER_RUN [SEEDS...]]
#   RESUME=1 bash bench/run_rhcr_ga.sh ...   continue interrupted runs (run_ga.py --resume:
#   generations are replayed from fitness_cache.json, then the GA goes on; 2026-11-13)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_rhcr_ga
N=$1; W=${2:-5}; shift 2; SEEDS=${@:-1 2 3 4 5}
EXTRA=""; [ -n "$RESUME" ] && EXTRA="--resume"
mkdir -p $OUT
for s in $SEEDS; do
  d=$OUT/rhcr_a${N}_s$s
  mkdir -p $d
  CUDA_VISIBLE_DEVICES="" $P run_ga.py --pop_size 100 --generations 500 --solver PBS --metric throughput \
    --num_agents $N --seed $s --num_workers $W --cache_file $d/fitness_cache.json --output_dir $d $EXTRA >> $d.log 2>&1 &
done
wait
echo "=== RHCR GA a$N done $(date +%T) ==="
