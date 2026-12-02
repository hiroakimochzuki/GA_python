#!/bin/bash
# Training-seed replicas (2026-11-23): are the differences between the 1-seed and
# 5-seed label models larger than what another training seed gives? Same settings
# as mNf_eta_s1N / mNf_etaS_s1N and their _ms5, with train_stage2_multiN.py --seed 1.
#   nohup bash bench/run_trainseed_check.sh > bench/data/multiseed/trainseed.log 2>&1 &
cd /home/suzlab/search/GA_python
P=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=""
S2="$P train/train_stage2_multiN.py --data bench/data/ga_train bench/data/trainset --agents 10 30 50 --film --epochs 40
    --target eta --heatmap_model model/s1N_heatmap_predictor.keras
    --init_from_model model/eta_huber_ft_throughput_predictor.keras --seed 1"
$S2 --rhcr_seeds 1 --name mNf_eta_s1N_t1 > train/runs/mNf_eta_s1N_t1.log 2>&1 &
$S2 --rhcr_seeds 1 --eta_link sigmoid --name mNf_etaS_s1N_t1 > train/runs/mNf_etaS_s1N_t1.log 2>&1 &
$S2 --rhcr_seeds 1 2 3 4 5 --name mNf_eta_s1N_ms5_t1 > train/runs/mNf_eta_s1N_ms5_t1.log 2>&1 &
$S2 --rhcr_seeds 1 2 3 4 5 --eta_link sigmoid --name mNf_etaS_s1N_ms5_t1 > train/runs/mNf_etaS_s1N_ms5_t1.log 2>&1 &
wait
echo "$(date '+%F %T') trained"
