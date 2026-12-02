"""Compute time of the GAs under one condition (2026-11-24, user request: the elapsed times of the
A* GA, the RHCR GA and the sigmoid surrogate GA came from runs with different numbers of workers
and different machine load, so they could not be compared).

Condition: one GA = one single-threaded process pinned to one physical core (CPUs 2-13 of the
i9-10940X, 14 cores x 2 threads; the hyper-thread siblings 16-27 and cores 0-1 are left idle),
12 such processes at a time, RHCR timeout 300 s as in the GAs.

  sigmoid GA (mNfesS): every run is run again in full (pop 100, 500 generations, GA seeds 1-5,
      N = 10-60) -> result_timing/mNfesS_a{N}_s{s}; its time is the measured elapsed time.
  A* GA / RHCR GA: every unique layout a run evaluated is in its fitness cache, with the solver
      runtime RHCR reported (total_runtime). A sample of them is evaluated again exactly as the GA
      does (build_layout_info + RHCREvaluator.evaluate, wall clock), and the run's total
      evaluation time is estimated with a ratio estimator:
        valid results V : sum_V total_runtime x (sum_S wall / sum_S total_runtime), S = sample of V
        None results U  : |U| x mean wall of a sample of U (invalid layouts and failed runs)
      RHCR GA at 30 agents: the original runs (result/out_pbs100_a30_seed*) have no cache, so one
      run is made again (result_timing/rhcr_a30_s1, 24 workers; only its cache is used).
  Check: A* GA a10 s1, a60 s1 and RHCR GA a10 s1 are also run again in full under the condition
      (result_timing/check_*), and their measured time is compared with the estimate; the
      difference is the GA's own overhead (selection, crossover, cache), added to the estimates.

Usage:
  python bench/time_same_condition.py plan       # sample the caches -> bench/data/timing/plan.json
  python bench/time_same_condition.py run        # GA runs + replay chunks on CPUs 2-13
  python bench/time_same_condition.py summarize  # -> bench/data/timing/summary.csv, by_n.csv
(bench/run_timing.sh does all of it, after the RHCR GA a30 run.)
"""

import argparse
import glob
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench/data/timing")
RES = os.path.join(ROOT, "result_timing")
P = "/home/suzlab/miniconda3/bin/python"
CPUS = list(range(2, 14))
NS = (10, 20, 30, 40, 50, 60)
K_VALID, K_NONE = 200, 40     # replay sample per run
CHUNK_SECONDS = 300           # replay work per worker process (estimated)
ENV1 = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "2"}
GA_COMMON = ["--pop_size", "100", "--generations", "500", "--metric", "throughput"]
SIG = ["--disable_cache", "--use_surrogate", "--solver", "PBS",
       "--throughput_model", "model/mNf_etaS_s1N_throughput_predictor.keras",
       "--heatmap_model", "model/s1N_heatmap_predictor.keras"]


def cache_runs():
    """(run id, N, variant, solver, run dir) of every A* / RHCR GA run with a fitness cache"""
    out = []
    for n in NS:
        for v, pat, solver in (("ASTAR", f"result_astar_ga/astar_a{n}_s*", "ASTAR"),
                               ("RHCR", f"result_rhcr_ga/rhcr_a{n}_s*", "PBS")):
            if v == "RHCR" and n == 30:
                pat = "result_timing/rhcr_a30_s*"
            for d in sorted(glob.glob(os.path.join(ROOT, pat))):
                if os.path.isdir(d) and os.path.exists(os.path.join(d, "fitness_cache.json")):
                    s = int(d.rsplit("_s", 1)[1])
                    out.append((f"{v}_a{n}_s{s}", n, v, solver, d))
    return out


def ga_jobs():
    """full GA runs under the condition: (tag, out dir, args); the checks first (longest)"""
    jobs = [("check", f"check_rhcr_a10_s1", ["--solver", "PBS", "--num_agents", "10", "--seed", "1"]),
            ("check", f"check_astar_a60_s1", ["--solver", "ASTAR", "--num_agents", "60", "--seed", "1"]),
            ("check", f"check_astar_a10_s1", ["--solver", "ASTAR", "--num_agents", "10", "--seed", "1"])]
    for n in NS:
        for s in range(1, 6):
            jobs.append(("sigmoid", f"mNfesS_a{n}_s{s}", SIG + ["--num_agents", str(n), "--seed", str(s)]))
    return jobs


def plan(_):
    os.makedirs(os.path.join(OUT, "chunks"), exist_ok=True)
    rng = random.Random(0)
    runs, chunks = {}, []
    for rid, n, v, solver, d in cache_runs():
        cache = json.load(open(os.path.join(d, "fitness_cache.json")))
        V = [(k, r) for k, r in cache.items() if r is not None and k.split(":")[1] == "1000"]
        U = [(k, r) for k, r in cache.items() if r is None and k.split(":")[1] == "1000"]
        runs[rid] = {"N": n, "variant": v, "dir": os.path.relpath(d, ROOT), "n_valid": len(V), "n_none": len(U),
                     "sum_rt_valid": sum(r["total_runtime"] for _, r in V)}
        sample = [("V", k, r) for k, r in rng.sample(V, min(K_VALID, len(V)))] + \
                 [("U", k, None) for k, _ in rng.sample(U, min(K_NONE, len(U)))]
        cur, est = [], 0.0
        for stratum, k, r in sample:
            cur.append({"run": rid, "N": n, "solver": solver, "stratum": stratum,
                        "genes": [int(x) for x in k.split(":")[-1].split(",")],
                        "rt": r["total_runtime"] if r else None, "cached": r["completed_tasks"] if r else None})
            est += (r["total_runtime"] * 1.3 + 0.2) if r else 60.0
            if est >= CHUNK_SECONDS:
                chunks.append(cur)
                cur, est = [], 0.0
        if cur:
            chunks.append(cur)
        print(f"{rid}: valid {len(V)}, none {len(U)}, solver {runs[rid]['sum_rt_valid'] / 3600:.2f} h")
    rng.shuffle(chunks)
    for i, c in enumerate(chunks):
        json.dump(c, open(os.path.join(OUT, "chunks", f"c{i:04d}.json"), "w"))
    json.dump({"runs": runs, "n_chunks": len(chunks), "cpus": CPUS}, open(os.path.join(OUT, "plan.json"), "w"), indent=1)
    print(f"{len(chunks)} chunks, {sum(map(len, chunks))} replays")


def worker(a):
    """replay one chunk on this (pinned) process; one JSON line per layout"""
    sys.path.insert(0, ROOT)
    from src import discrete, evaluator, facility, mapf_problem
    fac = facility.load_facilities_from_file(os.path.join(ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(ROOT, "dataset/flows_2_3.yaml"))
    tmp = os.path.join(a.tmp, f"w{os.getpid()}")
    evs = {}
    with open(a.out, "w") as f:
        for t in json.load(open(a.chunk)):
            key = (t["solver"], t["N"])
            if key not in evs:  # as src/ga.py builds it (rhcr_seed 0, timeout 300)
                evs[key] = evaluator.RHCREvaluator(tmp_dir=tmp, solver=t["solver"], num_agents=t["N"], seed=0)
            t0 = time.perf_counter()
            genes = t["genes"]
            poses = discrete.genes_to_grid_poses(genes)
            info = None
            if not discrete.has_collision(fac, poses):
                info = mapf_problem.create_layout(discrete.to_continuous_layout(fac, poses), flow, discrete.CELL_SIZE)
            res = evs[key].evaluate(info, "replay", target_step=1000) if info is not None else None
            wall = time.perf_counter() - t0
            f.write(json.dumps({"run": t["run"], "stratum": t["stratum"], "rt": t["rt"], "cached": t["cached"],
                                "got": res["completed_tasks"] if res else None,
                                "rt_now": res.get("total_runtime") if res else None, "wall": wall}) + "\n")
            f.flush()


def run(_):
    pl = json.load(open(os.path.join(OUT, "plan.json")))
    os.makedirs(os.path.join(OUT, "replay"), exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    tmp = os.path.join(RES, "tmp_replay")
    cpus = queue.Queue()
    for c in CPUS:
        cpus.put(c)
    lock = threading.Lock()
    env = {**os.environ, **ENV1}
    log = os.path.join(OUT, "ga_runs.csv")
    if not os.path.exists(log):
        open(log, "w").write("tag,name,cpu,start,end,seconds,returncode\n")
    done = {l.split(",")[1] for l in open(log).read().splitlines()[1:] if l.endswith(",0")}

    def ga(tag, name, args):
        d = os.path.join(RES, name)
        cpu = cpus.get()
        try:
            t0 = time.time()
            cmd = ["taskset", "-c", str(cpu), P, "run_ga.py"] + GA_COMMON + args + ["--num_workers", "1", "--output_dir", d]
            if tag == "check":
                cmd += ["--cache_file", os.path.join(d, "fitness_cache.json")]
            os.makedirs(d, exist_ok=True)
            with open(d + ".log", "w") as lf:
                rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            t1 = time.time()
            with lock:
                open(log, "a").write(f"{tag},{name},{cpu},{time.strftime('%F %T', time.localtime(t0))},"
                                     f"{time.strftime('%F %T', time.localtime(t1))},{t1 - t0:.1f},{rc}\n")
            print(f"{time.strftime('%F %T')} GA {name} cpu{cpu} {t1 - t0:.0f} s rc={rc}", flush=True)
        finally:
            cpus.put(cpu)

    def replay(i):
        src = os.path.join(OUT, "chunks", f"c{i:04d}.json")
        out = os.path.join(OUT, "replay", f"c{i:04d}.jsonl")
        n = len(json.load(open(src)))
        if os.path.exists(out) and sum(1 for _ in open(out)) == n:
            return
        cpu = cpus.get()
        try:
            subprocess.call(["taskset", "-c", str(cpu), P, os.path.abspath(__file__), "worker", "--chunk", src,
                             "--out", out, "--tmp", tmp], cwd=ROOT, env=env)
        finally:
            cpus.put(cpu)
        if i % 20 == 0:
            print(f"{time.strftime('%F %T')} replay chunk {i}/{pl['n_chunks']}", flush=True)

    with ThreadPoolExecutor(len(CPUS)) as ex:  # GA runs first (long), then the shuffled replay chunks
        futs = [ex.submit(ga, *j) for j in ga_jobs() if j[1] not in done]
        time.sleep(1)
        futs += [ex.submit(replay, i) for i in range(pl["n_chunks"])]
        for f in futs:
            f.result()
    print(f"{time.strftime('%F %T')} all done", flush=True)


def summarize(_):
    import pandas as pd
    pl = json.load(open(os.path.join(OUT, "plan.json")))
    rep = pd.concat([pd.read_json(p, lines=True) for p in sorted(glob.glob(os.path.join(OUT, "replay", "*.jsonl")))])
    ga_runs = pd.read_csv(os.path.join(OUT, "ga_runs.csv"))
    ga_runs = ga_runs[ga_runs.returncode == 0].drop_duplicates("name", keep="last").set_index("name")
    rng = np.random.default_rng(0)
    rows = []
    for rid, r in pl["runs"].items():
        s = rep[rep.run == rid]
        sv, su = s[s.stratum == "V"], s[s.stratum == "U"]
        if len(sv) == 0:
            continue

        def est(sv, su):
            t = r["sum_rt_valid"] * sv.wall.sum() / sv.rt.sum()
            return t + (r["n_none"] * su.wall.mean() if len(su) else 0.0)
        boot = [est(sv.sample(len(sv), replace=True, random_state=rng.integers(1 << 31)),
                    su.sample(len(su), replace=True, random_state=rng.integers(1 << 31)) if len(su) else su)
                for _ in range(1000)]
        rows.append({"run": rid, "N": r["N"], "variant": r["variant"], "n_evals": r["n_valid"] + r["n_none"],
                     "n_replayed": len(s), "same_result": float((sv.got == sv.cached).mean()),
                     "wall_per_rt": sv.wall.sum() / sv.rt.sum(), "eval_hours": est(sv, su) / 3600,
                     "eval_hours_lo": np.percentile(boot, 2.5) / 3600, "eval_hours_hi": np.percentile(boot, 97.5) / 3600})
    est_df = pd.DataFrame(rows)
    # GA overhead from the full runs of the checks: measured - estimated evaluation time
    over = []
    for name, rid in (("check_rhcr_a10_s1", "RHCR_a10_s1"), ("check_astar_a10_s1", "ASTAR_a10_s1"),
                      ("check_astar_a60_s1", "ASTAR_a60_s1")):
        if name in ga_runs.index and rid in set(est_df.run):
            m = ga_runs.loc[name, "seconds"] / 3600
            e = est_df.loc[est_df.run == rid, "eval_hours"].iloc[0]
            over.append(m - e)
            print(f"check {name}: measured {m:.3f} h, estimated evaluations {e:.3f} h, overhead {m - e:+.3f} h")
    overhead = float(np.mean(over)) if over else 0.0
    est_df["hours"] = est_df.eval_hours + overhead
    est_df["source"] = "replay estimate"
    sig = []
    for name, g in ga_runs[ga_runs.tag == "sigmoid"].iterrows():
        n, s = name.split("_a")[1].split("_s")
        sig.append({"run": f"mNfesS_a{n}_s{s}", "N": int(n), "variant": "mNfesS", "hours": g.seconds / 3600,
                    "source": "measured (full run)"})
    for name, g in ga_runs[ga_runs.tag == "check"].iterrows():
        v, n, s = name.split("_")[1:]
        sig.append({"run": name, "N": int(n[1:]), "variant": v.upper() + " (full run)", "hours": g.seconds / 3600,
                    "source": "measured (full run)"})
    allr = pd.concat([est_df, pd.DataFrame(sig)], ignore_index=True)
    allr.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    by = allr[~allr.variant.str.contains("full")].groupby(["N", "variant"]).agg(
        runs=("hours", "size"), hours=("hours", "mean"), hours_min=("hours", "min"), hours_max=("hours", "max"),
        same_result=("same_result", "mean")).reset_index()
    by.to_csv(os.path.join(OUT, "by_n.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(est_df.to_string(index=False))
        print(f"GA overhead added to the estimates: {overhead:.3f} h")
        print(by.pivot(index="N", columns="variant", values="hours"))


def full_dir(rid):
    return os.path.join(OUT, f"full_{rid}")


def full_plan(a):
    """every unique evaluation of one run (no sampling) -> bench/data/timing/full_<run>/chunks"""
    pl = json.load(open(os.path.join(OUT, "plan.json")))["runs"][a.run]
    solver = "PBS" if pl["variant"] == "RHCR" else "ASTAR"
    D = full_dir(a.run)
    os.makedirs(os.path.join(D, "chunks"), exist_ok=True)
    cache = json.load(open(os.path.join(ROOT, pl["dir"], "fitness_cache.json")))
    items = [(k, r) for k, r in cache.items() if k.split(":")[1] == "1000"]
    random.Random(0).shuffle(items)
    chunks, cur, est = [], [], 0.0
    for k, r in items:
        cur.append({"run": a.run, "N": pl["N"], "solver": solver, "stratum": "V" if r else "U",
                    "genes": [int(x) for x in k.split(":")[-1].split(",")],
                    "rt": r["total_runtime"] if r else None, "cached": r["completed_tasks"] if r else None})
        est += (r["total_runtime"] * 0.8 + 0.2) if r else 60.0
        if est >= CHUNK_SECONDS:
            chunks.append(cur)
            cur, est = [], 0.0
    if cur:
        chunks.append(cur)
    for i, c in enumerate(chunks):
        json.dump(c, open(os.path.join(D, "chunks", f"c{i:04d}.json"), "w"))
    json.dump({"run": a.run, "n_items": len(items), "n_chunks": len(chunks)}, open(os.path.join(D, "plan.json"), "w"))
    print(f"{a.run}: {len(items)} evaluations in {len(chunks)} chunks")


def full_run(a):
    """replay every chunk of full_plan, one single-threaded process per CPU in a.cpus"""
    D = full_dir(a.run)
    n = json.load(open(os.path.join(D, "plan.json")))["n_chunks"]
    os.makedirs(os.path.join(D, "replay"), exist_ok=True)
    cpus = queue.Queue()
    for c in [int(x) for x in a.cpus.split(",")]:
        cpus.put(c)
    env = {**os.environ, **ENV1}

    def one(i):
        src, out = os.path.join(D, "chunks", f"c{i:04d}.json"), os.path.join(D, "replay", f"c{i:04d}.jsonl")
        if os.path.exists(out) and sum(1 for _ in open(out)) == len(json.load(open(src))):
            return
        cpu = cpus.get()
        try:
            subprocess.call(["taskset", "-c", str(cpu), P, os.path.abspath(__file__), "worker", "--chunk", src,
                             "--out", out, "--tmp", os.path.join(RES, "tmp_replay")], cwd=ROOT, env=env)
        finally:
            cpus.put(cpu)
        if i % 50 == 0:
            print(f"{time.strftime('%F %T')} chunk {i}/{n}", flush=True)

    with ThreadPoolExecutor(cpus.qsize()) as ex:
        list(ex.map(one, range(n)))
    print(f"{time.strftime('%F %T')} all done", flush=True)


def full_check(a):
    """sum of every measured evaluation vs the sample estimate in summary.csv"""
    import pandas as pd
    D = full_dir(a.run)
    rep = pd.concat([pd.read_json(p, lines=True) for p in sorted(glob.glob(os.path.join(D, "replay", "*.jsonl")))])
    pl = json.load(open(os.path.join(D, "plan.json")))
    est = pd.read_csv(os.path.join(OUT, "summary.csv")).set_index("run").loc[a.run]
    v = rep[rep.stratum == "V"]
    res = {"run": a.run, "n_evals": pl["n_items"], "n_measured": len(rep), "same_result": float((v.got == v.cached).mean()),
           "measured_eval_hours": rep.wall.sum() / 3600, "measured_valid_hours": v.wall.sum() / 3600,
           "measured_none_hours": rep[rep.stratum == "U"].wall.sum() / 3600, "wall_per_rt_all": v.wall.sum() / v.rt.sum(),
           "estimated_eval_hours": est.eval_hours, "estimated_lo": est.eval_hours_lo, "estimated_hi": est.eval_hours_hi}
    res["error_pct"] = 100 * (res["estimated_eval_hours"] / res["measured_eval_hours"] - 1)
    ga = os.path.join(OUT, "ga_runs.csv")
    if a.ga_name and os.path.exists(ga):
        g = pd.read_csv(ga)
        g = g[(g.name == a.ga_name) & (g.returncode == 0)]
        if len(g):
            res["full_run_hours"] = g.seconds.iloc[-1] / 3600
            res["estimated_hours_with_overhead"] = est.hours
            res["full_run_error_pct"] = 100 * (est.hours / res["full_run_hours"] - 1)
    json.dump(res, open(os.path.join(D, "check.json"), "w"), indent=1)
    for k, x in res.items():
        print(f"{k:32s} {x}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub_full = [("full_plan", full_plan), ("full_run", full_run), ("full_check", full_check)]
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("plan").set_defaults(f=plan)
    sp.add_parser("run").set_defaults(f=run)
    sp.add_parser("summarize").set_defaults(f=summarize)
    w = sp.add_parser("worker")
    w.add_argument("--chunk")
    w.add_argument("--out")
    w.add_argument("--tmp")
    w.set_defaults(f=worker)
    for name, fn in sub_full:  # verification of one run: every evaluation replayed (2026-11-25)
        q = sp.add_parser(name)
        q.add_argument("--run", default="RHCR_a30_s1")
        q.add_argument("--cpus", default="3,4,5,6,7,8,9,10,11,12,13")
        q.add_argument("--ga_name", default="check_rhcr_a30_s1")
        q.set_defaults(f=fn)
    a = ap.parse_args()
    a.f(a)
