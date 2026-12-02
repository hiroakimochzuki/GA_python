#!/bin/bash
# 2026-11-13: user's 24 h budget for the 20/40/60-agent comparison.
# 1. At the deadline, stop the RHCR GAs result_rhcr_ga/rhcr_a{20,40,60}_s* safely: they were started
#    before the atomic cache save, so each is frozen (SIGSTOP) at a moment its fitness_cache.json
#    is valid JSON, then killed with its RHCR children. Resume later with
#    RESUME=1 bash bench/run_rhcr_ga.sh 20 3 1 2 3 ; RESUME=1 bash bench/run_rhcr_ga.sh 40 8 1 ; RESUME=1 bash bench/run_rhcr_ga.sh 60 9 1
# 2. Evaluate the checkpoint bests (bench/data/step4n/a{N}_rhcr), 3. bench/analyze_204060.py,
# 4. power off (systemctl poweroff; skipped when NO_POWEROFF is set).
# Usage: nohup bash bench/stop_eval_poweroff_204060.sh "2026-11-14 10:00" > bench/data/step4n/pipeline.log 2>&1 &
cd "$(dirname "$0")/.."
P=/home/suzlab/miniconda3/bin/python
DEADLINE=$(date -d "${1:-2026-11-14 10:00}" +%s)
PAT="output_dir result_rhcr_ga/rhcr_a(20|40|60)_s"
echo "start $(date '+%F %T'), deadline $(date -d @$DEADLINE '+%F %T')"
while [ $(date +%s) -lt $DEADLINE ] && pgrep -f "$PAT" >/dev/null; do sleep 60; done
echo "stopping $(date '+%F %T')"

descendants() { local c; for c in $(pgrep -P $1); do echo $c; descendants $c; done; }
for pid in $(pgrep -f "^/home/suzlab/miniconda3/bin/python run_ga.py .*$PAT"); do
  d=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -o "output_dir [^ ]*" | cut -d' ' -f2)
  for try in $(seq 1 30); do
    kill -STOP $pid
    if $P -c "import json,sys; json.load(open(sys.argv[1]))" $d/fitness_cache.json 2>/dev/null; then break; fi
    echo "  $d: cache being written, retry $try"; kill -CONT $pid; sleep 2
  done
  kids=$(descendants $pid)
  kill -KILL $pid $kids 2>/dev/null
  echo "  stopped $d (pid $pid), last gen $(tail -n 1 $d/evolution_log.csv | cut -d, -f1), cache $(stat -c %s $d/fitness_cache.json) bytes"
done
sleep 5

for N in 20 40 60; do
  D=bench/data/step4n/a${N}_rhcr
  CUDA_VISIBLE_DEVICES="" $P bench/analyze_step4.py layouts --out_dir $D --variants RHCR_$N \
    --checkpoints 10 25 50 75 100 125 150 200 250 300 400 499 2>&1 | grep -v -iE "tensorflow|protobuf"
  $P - $D $N <<'PY'
import sys, glob, pandas as pd
d, n = sys.argv[1], sys.argv[2]
l = pd.read_csv(f"{d}/layouts.csv", dtype=str); rows = []
# the RHCR GAs stop at different generations: add the last generation every seed reached
logs = {f.split("_s")[-1].split("/")[0]: pd.read_csv(f) for f in sorted(glob.glob(f"result_rhcr_ga/rhcr_a{n}_s*/evolution_log.csv"))}
last = min(int(e.generation.max()) for e in logs.values())
for s, e in logs.items():
    for g in sorted({last, int(e.generation.max())}):
        lid = f"RHCR_{n}_s{s}_g{g}"
        if lid not in set(l.layout_id):
            rows.append({"layout_id": lid, "source": f"RHCR_{n}", "group_id": f"S4:RHCR_{n}", "parent_id": "",
                         "origin": f"RHCR_{n}_s{s}/gen{g}", "genes": e.loc[e.generation == g, "best_genes"].iloc[0].strip()})
pd.concat([l, pd.DataFrame(rows)]).to_csv(f"{d}/layouts.csv", index=False)
print(d, len(l) + len(rows), "layouts, last common generation", last)
PY
  CUDA_VISIBLE_DEVICES="" timeout 3h $P bench/build_benchmark.py evaluate --out_dir $D --agents $N --workers 26 > $D/evaluate.log 2>&1
  tail -n 1 $D/evaluate.log
done

$P bench/analyze_204060.py > bench/data/step4n/analyze_204060.log 2>&1
tail -n 2 bench/data/step4n/analyze_204060.log
echo "done $(date '+%F %T')"
if [ -z "$NO_POWEROFF" ]; then
  echo "power off"; sync; systemctl poweroff
fi
