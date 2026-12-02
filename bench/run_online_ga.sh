#!/bin/bash
# GA with the surrogate updated during the run (src/online_update.py), same GA as
# mNfes (result_multiN/mNfes_a{N}_s*: pop 100, 500 generations, random mutation,
# Stage 1 s1N + Stage 2 mNf_eta_s1N, GA seeds 1-5) plus: every EVERY generations
# label TOP best predicted + RAND random individuals with RHCR (PBS, 1000 steps,
# RHCR seed 101, kept apart from the evaluation seeds 1-5) and fine-tune the Dense
# layers of Stage 2. 15 runs in parallel, 4 RHCR workers each.
# Usage: bash bench/run_online_ga.sh [TAG [EVERY [TOP [RAND [MODEL [HEATMAP]]]]]]
#   default: mNfo 25 8 4 mNf_eta_s1N s1N  -> result_online/mNfo_a{N}_s*
#   EXTRA env: more run_ga.py options, e.g.
#   EXTRA="--online_update_keep_prediction" bash bench/run_online_ga.sh mNfok
#   (labels only train the model; the fitness stays the prediction)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_online
TAG=${1:-mNfo}
EVERY=${2:-25}
TOP=${3:-8}
RAND=${4:-4}
MODEL=${5:-mNf_eta_s1N}
HEATMAP=${6:-s1N}
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --solver PBS --metric throughput --throughput_model model/${MODEL}_throughput_predictor.keras --heatmap_model model/${HEATMAP}_heatmap_predictor.keras --online_update_every $EVERY --online_update_top $TOP --online_update_random $RAND --online_update_workers 4 $EXTRA"
mkdir -p $OUT
for n in 10 30 50; do
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON --num_agents $n --seed $s --output_dir $OUT/${TAG}_a${n}_s$s > $OUT/${TAG}_a${n}_s$s.log 2>&1 &
  done
done
wait
echo "=== online-update GA runs ($TAG) done $(date +%T) ==="
