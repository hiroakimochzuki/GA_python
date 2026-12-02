#!/bin/bash
# Option 2: one GA for all fleet sizes. Same GA as B0 (pop 100, 500 generations,
# random mutation, GA seeds 1-5); Stage 2 = mN2_film scored at 10, 30 and 50
# agents. The objective is agg_N(pred_N / ref_N), with ref_N = the final best
# prediction of the single-N GAs with the same model (result_multiN/mNf_a{N}_s*,
# mean over seeds), so 1 means "as good as the GA specialised to N".
#   mix_mean: mean over N      mix_min: worst N
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_multiN
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --solver PBS --metric throughput \
 --throughput_model model/mN2_film_throughput_predictor.keras \
 --objective_agents 10 30 50 --objective_refs 10:0.934 30:2.541 50:3.704"
mkdir -p $OUT
for agg in mean min; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --objective_agg $agg --seed $s --output_dir $OUT/mix_${agg}_s$s \
      > $OUT/mix_${agg}_s$s.log 2>&1 &
  done
done
wait
echo "=== multi-N objective GA runs done $(date +%T) ==="
