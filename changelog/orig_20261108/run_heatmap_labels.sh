#!/bin/bash
# Stage 1 labels at several agent counts (2026-11-07): rerun the multi-N labels
# (RHCR seed 1, 1000 steps, N = 10/30/50) of the GA region and the CNN training
# layouts and keep the path/stay heatmaps of every run
# (bench/data/<set>/heatmaps/a<N>_s1/<layout_id>.npy). RHCR is deterministic, so
# the reruns must reproduce results.csv (checked in heatmaps/rerun_check.csv).
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
for D in ga_train trainset; do
  $P -u bench/build_benchmark.py evaluate --out_dir bench/data/$D --agents 10 30 50 --seeds 1 \
    --workers ${WORKERS:-24} --heatmaps >> bench/data/$D/heatmaps.log 2>&1
  echo "done $D $(date +%T)"
done
echo "=== heatmap labels done $(date +%T) ==="
