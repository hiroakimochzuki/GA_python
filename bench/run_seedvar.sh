#!/bin/bash
# RHCR seed-variance study: 30 agents, 6 layouts x RHCR seeds 1..100 x 10000 steps.
# Starts now with W_EARLY workers on the cores the 60-agent RHCR GA leaves free;
# once that GA is gone, restarts with W_FULL workers (evaluate resumes: rows already
# in results.csv are skipped; a killed run is simply redone). Then analyses.
#   nohup bash bench/run_seedvar.sh > bench/data/seedvar/run.log 2>&1 &
cd /home/suzlab/search/GA_python
PY=/home/suzlab/miniconda3/bin/python
export CUDA_VISIBLE_DEVICES=""
D=bench/data/seedvar/a30
CK="$(seq 50 50 950) $(seq 1000 100 9900)"
SEEDS="$(seq 1 ${NSEEDS:-100})"
ga_running() { pgrep -f "output_dir result_rhcr_ga/rhcr_a60_s1" > /dev/null; }
ev() {  # workers
    $PY bench/build_benchmark.py evaluate --out_dir $D --agents 30 --seeds $SEEDS \
        --target_step 10000 --checkpoints $CK --timeout 7200 --workers $1 >> bench/data/seedvar/evaluate_a30.log 2>&1
}
$PY bench/seedvar_layouts.py
if ga_running; then
    echo "$(date '+%F %T') GA running: ${W_EARLY:-2} workers"
    ev ${W_EARLY:-2} &
    EVPID=$!
    while ga_running && kill -0 $EVPID 2> /dev/null; do sleep 60; done
    if kill -0 $EVPID 2> /dev/null; then
        echo "$(date '+%F %T') GA done: restarting with ${W_FULL:-26} workers"
        PYPID=$(pgrep -P $EVPID -f build_benchmark.py)
        PYPID=${PYPID:-$EVPID}
        kill -STOP $PYPID
        for c in $(pgrep -P $PYPID); do kill -9 $c; done
        kill -9 $PYPID
        wait $EVPID 2> /dev/null
        ev ${W_FULL:-26}
    fi
else
    ev ${W_FULL:-26}
fi
echo "$(date '+%F %T') evaluation done"
$PY bench/analyze_seedvar.py > bench/data/seedvar/analyze.log 2>&1
echo "$(date '+%F %T') all done"
