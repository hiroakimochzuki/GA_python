#!/bin/bash
# One-way aisles, GA with the direction-aware surrogate (model/dir_ft, fine-tuned
# from s5_huber_ft). Same GA as B0 (30 agents, pop 100, 500 generations, random
# mutation, GA seeds 1-5, no cache).
#   rule3:   fixed rule (busiest 25% of the segments of >= 3 cells one-way)
#   search:  rule as the start, then local search over segment directions for
#            the 10 best layouts of each generation (3 rounds x 16 changes)
#   propose: same search, started from the proposal model instead of the rule
# Usage: bash bench/run_oneway_sur_ga.sh rule3 search   (default: all three)
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
OUT=result_oneway
RULE="rule:frac=0.25,min_len=3,phase_h=0,phase_v=0,axes=hv"
SEARCH="top_k=10,rounds=3,proposals=16"
COMMON="--pop_size 100 --generations 500 --disable_cache --use_surrogate --num_agents 30 --solver PBS --metric throughput \
 --throughput_model model/dir_ft_throughput_predictor.keras"
VARIANTS=${@:-rule3 search propose}
mkdir -p $OUT
for v in $VARIANTS; do
  case $v in
    rule3)   OPT=(--direction_rule "$RULE") ;;
    search)  OPT=(--direction_rule "$RULE" --dir_search "$SEARCH") ;;
    propose) OPT=(--dir_search "$SEARCH,init=model,proposal_model=model/dirprop_direction_proposal.keras") ;;
  esac
  for s in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON "${OPT[@]}" --seed $s --output_dir $OUT/sur_${v}_s$s \
      > $OUT/sur_${v}_s$s.log 2>&1 &
  done
done
wait
echo "=== one-way surrogate GA runs ($VARIANTS) done $(date +%T) ==="
