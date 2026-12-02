#!/bin/bash
# GA を1本回す：シグモイド代理モデル / RHCR / A* のどれかを適応度にする。
# 設定（100個体、500世代、ランダム突然変異、スループット最大化）は、比較に使った
# result_multiN/mNfesS_*、result_rhcr_ga/rhcr_*、result_astar_ga/astar_* と同じ。
#
# 使い方: bash manual/run_ga.sh METHOD N SEED [WORKERS] [OUT_DIR]
#   METHOD   sigmoid | rhcr | astar
#   N        エージェント台数（例 10, 30, 50）
#   SEED     GA の乱数シード（比較では 1〜5）
#   WORKERS  RHCR / A* を同時にいくつ走らせるか（既定 1。sigmoid では使われない）
#   OUT_DIR  出力先（既定 result_manual/<METHOD>_a<N>_s<SEED>）。ログは <OUT_DIR>.log
# 環境変数:
#   RESUME=1   途中で止まった RHCR / A* の実行を続きから（キャッシュから世代を再生してから再開）
#   PYTHON=... 使う python（既定 /home/suzlab/miniconda3/bin/python）
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-/home/suzlab/miniconda3/bin/python}
METHOD=$1; N=$2; SEED=$3; W=${4:-1}
if [ -z "$SEED" ]; then
  sed -n '2,14p' "$0"; exit 1
fi
OUT=${5:-result_manual/${METHOD}_a${N}_s${SEED}}

COMMON="--pop_size 100 --generations 500 --metric throughput --num_agents $N --seed $SEED --output_dir $OUT"
case $METHOD in
  sigmoid)  # 代理モデル: Stage 1 = s1N（台数入り U-Net）、Stage 2 = mNf_etaS_s1N（シグモイド出力）
    ARGS="--use_surrogate --disable_cache --solver PBS \
      --heatmap_model model/s1N_heatmap_predictor.keras \
      --throughput_model model/mNf_etaS_s1N_throughput_predictor.keras" ;;
  rhcr)     # RHCR（PBS、1000 ステップ、RHCR シード 1）を1回走らせた完了タスク数 / 1000
    ARGS="--solver PBS --num_workers $W --cache_file $OUT/fitness_cache.json" ;;
  astar)    # RHCR --solver ASTAR（各エージェントが最短経路を進み、衝突は無視）
    ARGS="--solver ASTAR --num_workers $W --cache_file $OUT/fitness_cache.json" ;;
  *) echo "METHOD は sigmoid / rhcr / astar のどれか"; exit 1 ;;
esac

if [ -n "$RESUME" ]; then
  [ "$METHOD" = sigmoid ] && { echo "sigmoid は RESUME できない（最初から回しても 15 分ほど）"; exit 1; }
  ARGS="$ARGS --resume"
fi
mkdir -p "$OUT"
echo "start $(date '+%F %T')  $METHOD N=$N seed=$SEED -> $OUT  (log: $OUT.log)"
if [ -n "$RESUME" ]; then
  CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON $ARGS >> "$OUT.log" 2>&1
else
  CUDA_VISIBLE_DEVICES="" $P run_ga.py $COMMON $ARGS > "$OUT.log" 2>&1
fi
rc=$?
echo "done  $(date '+%F %T')  rc=$rc"
grep -E "Best Fitness:" "$OUT.log" | tail -n 1
