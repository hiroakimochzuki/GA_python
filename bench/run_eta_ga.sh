#!/bin/bash
# Idea 1 (2026-11-07): Stage 2 that learns eta = throughput / free-flow bound,
# where the bound is the classical FLP term (N / mean Induct-Eject distance,
# computed exactly). Same GA as B0 (result_step2/sur30_s*, GA seeds 1-5) and the
# throughput models it is compared with:
#   eta_huber    <-> s3_huber     (R_huber, result_step3ga)
#   eta_s5_huber <-> s5_huber     (S5h, result_step5)
#   eta_huber_ft <-> s5_huber_ft  (S5ft, result_step5)
# Usage: bash bench/run_eta_ga.sh [MODEL ...]   (default: all three)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_eta
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput"
MODELS=${@:-eta_huber eta_s5_huber eta_huber_ft}
mkdir -p $OUT
for m in $MODELS; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --throughput_model model/${m}_throughput_predictor.keras \
      --seed $s --output_dir $OUT/ga_${m}_s$s > $OUT/ga_${m}_s$s.log 2>&1 &
  done
done
wait
echo "=== eta GA runs done ($MODELS) $(date +%T) ==="
