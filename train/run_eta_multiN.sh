#!/bin/bash
# eta x multi-N (2026-11-07): Stage 2 learns eta = throughput / (N / d) at
# N = 10/30/50, and Stage 1 takes N too. Same data and Stage 2 body as mN2_film
# (bench/data/ga_train + trainset, 1000 steps, RHCR seed 1, FiLM).
#   bash train/run_eta_multiN.sh stage2_fixed  -> mNf_eta        (Stage 1 = filtered, N-blind)
#   bash train/run_eta_multiN.sh stage1        -> s1N            (Stage 1 with N, FiLM)
#                                                 s1N_nofilm     (same labels, N ignored: control)
#   bash train/run_eta_multiN.sh stage2_s1N    -> mNf_eta_s1N    (proposal: both)
#                                                 mNf_s1N        (Stage 1 with N, throughput target)
#                                                 mNf_eta_s1N0   (control Stage 1, eta target)
# stage1 and stage2_s1N need the heatmap labels (bench/run_heatmap_labels.sh).
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
D="--data bench/data/ga_train bench/data/trainset"
S2="$P train/train_stage2_multiN.py $D --agents 10 30 50 --film --epochs 40"
run() { name=$1; shift; "$@" > "train/runs/$name.log" 2>&1 && echo "done $name $(date +%T)" || echo "FAILED $name $(date +%T)"; }
mkdir -p train/runs
case "$1" in
  stage2_fixed)
    run mNf_eta $S2 --name mNf_eta --target eta --init_from_model model/eta_huber_ft_throughput_predictor.keras ;;
  stage1)
    run s1N $P train/train_stage1_multiN.py --name s1N $D &
    run s1N_nofilm $P train/train_stage1_multiN.py --name s1N_nofilm --no_film $D &
    wait ;;
  stage2_s1N)
    run mNf_eta_s1N $S2 --name mNf_eta_s1N --target eta --heatmap_model model/s1N_heatmap_predictor.keras \
      --init_from_model model/eta_huber_ft_throughput_predictor.keras &
    run mNf_s1N $S2 --name mNf_s1N --heatmap_model model/s1N_heatmap_predictor.keras \
      --init_from_model model/s5_huber_ft_throughput_predictor.keras &
    run mNf_eta_s1N0 $S2 --name mNf_eta_s1N0 --target eta --heatmap_model model/s1N_nofilm_heatmap_predictor.keras \
      --init_from_model model/eta_huber_ft_throughput_predictor.keras &
    wait ;;
  *) echo "usage: $0 stage2_fixed|stage1|stage2_s1N"; exit 1 ;;
esac
echo "=== $1 done $(date +%T) ==="
