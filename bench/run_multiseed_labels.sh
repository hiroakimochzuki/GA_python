#!/bin/bash
# Stage 2 training labels averaged over RHCR seeds (2026-11-19).
# The labels of bench/data/ga_train and bench/data/trainset (N = 10/30/50, 1000 steps)
# were one RHCR run (seed 1). Add seeds 2-5, one seed at a time over both sets, also
# keeping the Stage 1 heatmaps of every run (heatmaps/a<N>_s<seed>/) and the counts at
# steps 200 and 500. train_stage2_multiN.py averages all seeds in results.csv
# (--rhcr_seeds picks a subset). After seed 3, train the proposal (eta) and the
# sigmoid model on the seed 1-3 mean (*_ms3); after seed 5 on the seed 1-5 mean (*_ms5);
# each time also run bench/analyze_nscan.py (truth: seeds 1-5 on 300 layouts).
#   nohup bash bench/run_multiseed_labels.sh > bench/data/multiseed_labels.log 2>&1 &
# Resume after an interruption: run it again (finished runs are skipped:
# their heatmap file exists); SEEDS="4 5" skips the ms3 training.
cd /home/suzlab/search/GA_python
P=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=""
W=${WORKERS:-26}
train() {  # suffix seeds...
    sfx=$1; shift
    S2="$P train/train_stage2_multiN.py --data bench/data/ga_train bench/data/trainset --agents 10 30 50 --film --epochs 40
        --target eta --heatmap_model model/s1N_heatmap_predictor.keras
        --init_from_model model/eta_huber_ft_throughput_predictor.keras --rhcr_seeds $*"
    echo "$(date '+%F %T') training *_$sfx (RHCR seeds $*)"
    $S2 --name mNf_eta_s1N_$sfx > train/runs/mNf_eta_s1N_$sfx.log 2>&1 &
    $S2 --name mNf_etaS_s1N_$sfx --eta_link sigmoid > train/runs/mNf_etaS_s1N_$sfx.log 2>&1 &
    wait
    $P bench/analyze_nscan.py > bench/data/nscan/analyze_$sfx.log 2>&1
    echo "$(date '+%F %T') trained *_$sfx; nscan: bench/data/nscan/analyze_$sfx.log"
}
for s in ${SEEDS:-2 3 4 5}; do
    for D in ga_train trainset; do
        $P -u bench/build_benchmark.py evaluate --out_dir bench/data/$D --agents 10 30 50 --seeds $s \
            --checkpoints 200 500 --workers $W --heatmaps >> bench/data/$D/multiseed.log 2>&1
        echo "$(date '+%F %T') seed $s $D done"
    done
    [ "$s" = 3 ] && train ms3 1 2 3
done
train ms5 1 2 3 4 5
echo "$(date '+%F %T') all done"
