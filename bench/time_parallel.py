"""A* / RHCR GA time with W parallel workers on this PC (2026-12-02, user request: the
same-condition times in bench/data/timing are for one physical core; how long would the GAs take
with all cores of the i9-10940X: 14 physical cores, 28 logical CPUs?).

With --num_workers W, src/ga.py submits the 100 individuals of a generation to a
ThreadPoolExecutor(W) in index order and waits for all of them before the next generation, so the
time is not (1-core time) / W: each generation waits for its slowest evaluation, and a layout that
appears twice in one generation may be evaluated twice.

  replay    rerun each GA (pop 100, 500 generations, its GA seed) from an EMPTY cache, with
            RHCREvaluator.evaluate replaced by a lookup in the run's fitness_cache.json, so the
            GA makes exactly the decisions of the original run (fresh failures score 300 and
            cached ones 2000, as in src/ga.py). The per-generation best is checked against the
            original evolution_log.csv. For every generation it records, in submission order,
            the individuals that are new (not in an earlier generation) and their single-core
            wall time: valid result = total_runtime x wall_per_rt of the run (bench/data/timing/
            summary.csv, measured by replaying a sample on one core); RHCR failure = mean wall
            of the failures in that replay sample; invalid layout = 0.
            -> bench/data/timing/parallel/<run>.json
  simulate  list-schedule every generation on W workers (FIFO in index order, as the executor
            does; an individual whose key finished earlier in the generation is a cache hit,
            one whose key is still running is evaluated again), each evaluation slowed by a
            factor c(W) (all cores busy: memory/turbo, hyper-threading at W > 14), plus the GA's
            own overhead. c(W) is fitted to the measured full runs of bench/run_parallel_check.sh.
            -> bench/data/timing/parallel_summary.csv, parallel_by_n.csv

Usage:
  python bench/time_parallel.py replay [--jobs 4] [--runs ASTAR_a30_s1 ...]
  python bench/time_parallel.py simulate
"""

import argparse
import glob
import heapq
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "bench/data/timing")
PAR = os.path.join(OUT, "parallel")
WORKERS = (1, 14, 28)


def load_csv(path):
    import csv
    return list(csv.DictReader(open(path)))


def failure_wall(rid):
    """mean single-core wall (s) of RHCR failures (valid layout, None) in the replay sample of rid"""
    walls = []
    for p in glob.glob(os.path.join(OUT, "replay", "*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r["run"] == rid and r["stratum"] == "U" and r["wall"] > 0.5:
                walls.append(r["wall"])
    return (sum(walls) / len(walls), len(walls)) if walls else (None, 0)


def replay_one(rid):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from src.ga import GeneticAlgorithm
    plan = json.load(open(os.path.join(OUT, "plan.json")))["runs"][rid]
    summ = {r["run"]: r for r in load_csv(os.path.join(OUT, "summary.csv"))}[rid]
    ratio = float(summ["wall_per_rt"])
    fail_wall, n_fail_sample = failure_wall(rid)
    d = os.path.join(ROOT, plan["dir"])
    full = json.load(open(os.path.join(d, "fitness_cache.json")))
    n, seed = plan["N"], int(rid.rsplit("_s", 1)[1])
    solver = "ASTAR" if plan["variant"] == "ASTAR" else "PBS"
    tmp = tempfile.mkdtemp(prefix=f"tp_{rid}_", dir=os.path.join(ROOT, "scratch"))
    ga = GeneticAlgorithm(
        facilities_path=os.path.join(ROOT, "dataset/facilities_2_3.yaml"),
        flows_path=os.path.join(ROOT, "dataset/flows_2_3.yaml"),
        pop_size=100, generations=500, pc=0.8, pm_swap=0.2, pm_pose=0.3, tournament_size=2, elite_size=5,
        lifelong_exe="/home/suzlab/search/RHCR/lifelong", metric="throughput", target_step=1000,
        cache_file=os.path.join(tmp, "cache.json"), output_dir=tmp, crossover_mode="uniform_facility",
        seed=seed, solver=solver, num_agents=n, num_workers=1)
    ga.cache = {}
    ga.save_cache = lambda *a, **k: None
    state = {"key": None, "gen": -1}
    gens = []          # per generation: [[idx, key id, wall], ...] of individuals new in that generation
    seen, kid = set(), {}
    fails_unknown = [0]

    def key_str(key):
        return f"{key[0]}:{key[1]}:{key[2]}:" + ",".join(map(str, key[3:]))

    def fake_evaluate(info, iid, target_step=None, **kw):
        return full.get(key_str(state["key"]))

    ga.evaluator.evaluate = fake_evaluate
    orig_eval = ga.evaluate_fitness
    pending = {}

    def wrapped(genes, iid):
        g, i = (int(x) for x in iid[3:].split("_ind"))
        if g != state["gen"]:
            seen.update(pending.pop("keys", set()))
            state["gen"] = g
            gens.append([])
            pending["keys"] = set()
        key = ga._cache_key(genes)
        state["key"] = key
        if key not in seen:
            pending["keys"].add(key)
            ks = key_str(key)
            k = kid.setdefault(ks, len(kid))
            r = full.get(ks, "missing")
            if r == "missing":
                raise RuntimeError(f"{rid}: key not in the cache (gen {g})")
            if r is not None:
                w = r["total_runtime"] * ratio
            else:
                info, _ = ga._build_layout_info(genes, ("probe",) + key)
                ga.cache.pop(("probe",) + key, None)
                if info is None:
                    w = 0.0
                else:
                    w = fail_wall if fail_wall is not None else -1.0
                    fails_unknown[0] += fail_wall is None
            gens[-1].append([i, k, round(w, 4)])
        return orig_eval(genes, iid)

    ga.evaluate_fitness = wrapped
    t0 = time.time()
    try:
        ga.run()
    except Exception as e:  # the final best-layout run with save_paths_dir is not needed
        print(f"{rid}: after the loop: {type(e).__name__}: {e}")
    # check against the original run
    import csv
    orig = [r for r in csv.DictReader(open(os.path.join(d, "evolution_log.csv")))]
    mine = [r for r in csv.DictReader(open(os.path.join(tmp, "evolution_log.csv")))]
    same = sum(a["best_fitness"] == b["best_fitness"] and a.get("best_genes") == b.get("best_genes")
               for a, b in zip(orig, mine))
    out = {"run": rid, "N": n, "variant": plan["variant"], "wall_per_rt": ratio, "fail_wall": fail_wall,
           "n_fail_sample": n_fail_sample, "fails_unknown": fails_unknown[0],
           "gens_compared": min(len(orig), len(mine)), "gens_same": same,
           "n_new": sum(map(len, gens)), "one_core_eval_hours": sum(w for g in gens for _, _, w in g) / 3600,
           "estimate_eval_hours": float(summ["eval_hours"]), "seconds": round(time.time() - t0, 1), "gens": gens}
    os.makedirs(PAR, exist_ok=True)
    json.dump(out, open(os.path.join(PAR, f"{rid}.json"), "w"))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return (f"{rid}: gens same {same}/{out['gens_compared']}, new {out['n_new']} (cache {len(full)}), "
            f"1-core evals {out['one_core_eval_hours']:.2f} h vs estimate {out['estimate_eval_hours']:.2f} h, "
            f"{out['seconds']:.0f} s")


def replay(a):
    runs = a.runs or list(json.load(open(os.path.join(OUT, "plan.json")))["runs"])
    runs = [r for r in runs if a.redo or not os.path.exists(os.path.join(PAR, f"{r}.json"))]
    with ProcessPoolExecutor(a.jobs) as ex:
        for msg in ex.map(replay_one, runs):
            print(msg, flush=True)


def gen_time(tasks, w, c):
    """makespan of one generation: tasks = [(idx, key, wall)] of new individuals in index order;
    cache hits take no time. FIFO on w workers; a key already finished is a hit, one still running
    is evaluated again (src/ga.py has no lock)."""
    free = [0.0] * w
    heapq.heapify(free)
    done_at = {}
    end = 0.0
    for _, k, wall in tasks:
        t = heapq.heappop(free)
        if k in done_at and done_at[k] <= t:
            heapq.heappush(free, t)
            continue
        f = t + wall * c
        done_at[k] = min(done_at.get(k, f), f)
        heapq.heappush(free, f)
        end = max(end, f)
    return end


def sim_run(p, w, c):
    return sum(gen_time(g, w, c) for g in p["gens"])


def simulate(a):
    import numpy as np
    summ = {r["run"]: r for r in load_csv(os.path.join(OUT, "summary.csv"))}
    runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(PAR, "*.json")))}
    overhead = {r: (float(s["hours"]) - float(s["eval_hours"])) * 3600 for r, s in summ.items() if s["eval_hours"]}
    # measured full runs with W workers (bench/run_parallel_check.sh): fit c(W)
    meas = {}
    for r in load_csv(os.path.join(OUT, "ga_runs.csv")):
        if r["tag"] == "par" and r["returncode"] == "0":
            w, v, n, s = r["name"].split("_")             # par14_astar_a30_s1
            rid = f"{'ASTAR' if v == 'astar' else 'RHCR'}_{n}_{s}"
            meas[(int(w[3:]), rid)] = float(r["seconds"])
    cfit = {1: 1.0}
    for w in WORKERS[1:]:
        pts = [(rid, sec) for (ww, rid), sec in meas.items() if ww == w and rid in runs]
        if not pts:
            cfit[w] = None
            continue
        # seconds = sim(c) + overhead; sim is linear in c
        num = sum((sec - overhead[rid]) * sim_run(runs[rid], w, 1.0) for rid, sec in pts)
        den = sum(sim_run(runs[rid], w, 1.0) ** 2 for rid, _ in pts)
        cfit[w] = num / den
        for rid, sec in pts:
            pred = sim_run(runs[rid], w, cfit[w]) + overhead[rid]
            print(f"W={w} {rid}: measured {sec / 3600:.3f} h, model {pred / 3600:.3f} h "
                  f"(no slowdown {(sim_run(runs[rid], w, 1.0) + overhead[rid]) / 3600:.3f} h)")
    print("slowdown per evaluation c(W):", {w: (None if c is None else round(c, 3)) for w, c in cfit.items()})
    rows = []
    for rid, p in runs.items():
        row = {"run": rid, "N": p["N"], "variant": p["variant"], "gens_same": p["gens_same"],
               "one_core_hours": float(summ[rid]["hours"])}
        for w in WORKERS[1:]:
            for c, tag in ((1.0, "ideal"), (cfit.get(w), "fit")):
                if c is not None:
                    row[f"W{w}_{tag}_hours"] = (sim_run(p, w, c) + overhead[rid]) / 3600
            row[f"W{w}_bound_hours"] = sum(max(x[2] for x in g) if g else 0 for g in p["gens"]) / 3600
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows).sort_values(["variant", "N", "run"])
    df.to_csv(os.path.join(OUT, "parallel_summary.csv"), index=False)
    num = [c for c in df.columns if c.endswith("hours")]
    by = df.groupby(["N", "variant"])[num].mean().reset_index()
    by.insert(2, "runs", df.groupby(["N", "variant"]).size().values)
    by.to_csv(os.path.join(OUT, "parallel_by_n.csv"), index=False)
    json.dump({"c": cfit, "measured": {f"{w}:{r}": s for (w, r), s in meas.items()}},
              open(os.path.join(OUT, "parallel_fit.json"), "w"), indent=1)
    with pd.option_context("display.width", 250, "display.float_format", "{:.2f}".format):
        print(by.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("replay")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--runs", nargs="*")
    r.add_argument("--redo", action="store_true")
    sp.add_parser("simulate")
    a = p.parse_args()
    {"replay": replay, "simulate": simulate}[a.cmd](a)


if __name__ == "__main__":
    main()
