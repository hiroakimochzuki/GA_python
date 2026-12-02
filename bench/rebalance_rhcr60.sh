#!/bin/bash
# 2026-11-16: when the resumed 40-agent RHCR GA finishes, restart the 60-agent one with all
# 26 workers (run_ga.py --resume replays from the cache; the worker count does not change the run).
cd "$(dirname "$0")/.."
P40="output_dir result_rhcr_ga/rhcr_a40_s1"; P60="^/home/suzlab/miniconda3/bin/python run_ga.py .*output_dir result_rhcr_ga/rhcr_a60_s1"
while pgrep -f "$P40" >/dev/null; do sleep 60; done
echo "a40 done $(date '+%F %T'): $(tail -n 1 result_rhcr_ga/rhcr_a40_s1/evolution_log.csv | cut -d, -f1,2,5)"
pid=$(pgrep -f "$P60") || { echo "a60 not running"; exit 0; }
descendants() { local c; for c in $(pgrep -P $1); do echo $c; descendants $c; done; }
kids=$(descendants $pid); kill -KILL $pid $kids 2>/dev/null; sleep 5
echo "a60 stopped at gen $(tail -n 1 result_rhcr_ga/rhcr_a60_s1/evolution_log.csv | cut -d, -f1); restarting with 26 workers"
RESUME=1 bash bench/run_rhcr_ga.sh 60 26 1
echo "a60 done $(date '+%F %T')"
