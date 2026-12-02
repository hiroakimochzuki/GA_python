#!/bin/bash
# Does a Stage 2 trained with a ranking loss lead the GA to better layouts?
# Same GA as B0 (result_step2/sur30_s*, GA seeds 1-5, tournament selection, so
# only the order of the predictions matters); only the throughput model changes.
#   s3_huber:        Huber, same script/split/seed as the ranking models (loss-only baseline)
#   s3_toprank_rand: pairwise loss weighted towards the top, random batches
#   s3_listnet:      listnet
#   s5_listnet:      listnet + GA-region data (compare with S5h = s5_huber)
# 20 runs in parallel.
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_step3ga
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput"
mkdir -p $OUT
for m in s3_huber s3_toprank_rand s3_listnet s5_listnet; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --throughput_model model/${m}_throughput_predictor.keras \
      --seed $s --output_dir $OUT/ga_${m}_s$s > $OUT/ga_${m}_s$s.log 2>&1 &
  done
done
wait
echo "=== ranking-loss GA runs done $(date +%T) ==="
