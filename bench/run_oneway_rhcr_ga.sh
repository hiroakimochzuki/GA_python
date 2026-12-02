#!/bin/bash
# One-way aisles, GA with RHCR as the fitness (same GA as the RHCR-only GA
# result/out_pbs100_a30_seed*: PBS, 30 agents, 1000 steps, one RHCR run at RHCR
# seed 0 (= 1), pop 100, 500 generations), GA seeds 1-3, 4 RHCR workers each.
#   rule5:    fixed rule (busiest 25% of the segments of >= 3 cells one-way, alternating by row/column)
#   rulegene: rule parameters as 5 extra genes searched by the GA (frac 0 = no one-way)
# Each run keeps its own cache file (runs in parallel must not share one).
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_oneway
COMMON="--pop_size 100 --generations 500 --num_agents 30 --solver PBS --metric throughput --target_step 1000 --num_workers 4"
RULE="rule:frac=0.25,min_len=3,phase_h=0,phase_v=0,axes=hv"
mkdir -p $OUT
for s in 1 2 3; do
  $P run_ga.py $COMMON --direction_rule "$RULE" --seed $s --output_dir $OUT/rhcr_rule5_s$s \
    --cache_file $OUT/rhcr_rule5_s$s.cache.json > $OUT/rhcr_rule5_s$s.log 2>&1 &
  $P run_ga.py $COMMON --direction_genes --seed $s --output_dir $OUT/rhcr_rulegene_s$s \
    --cache_file $OUT/rhcr_rulegene_s$s.cache.json > $OUT/rhcr_rulegene_s$s.log 2>&1 &
done
wait
echo "=== one-way RHCR GA runs done $(date +%T) ==="
