#!/bin/bash
# Step 5: does a Stage 2 model trained with GA-region data lead the GA to better
# layouts? Same GA as B0 (result_step2/sur30_s*, GA seeds 1-5); only the
# throughput model changes. 10 runs in parallel.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_step5
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput"
mkdir -p $OUT
for m in s5_huber s5_huber_ft; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --throughput_model model/${m}_throughput_predictor.keras \
      --seed $s --output_dir $OUT/ga_${m}_s$s > $OUT/ga_${m}_s$s.log 2>&1 &
  done
done
wait
echo "=== step5 GA runs done $(date +%T) ==="
