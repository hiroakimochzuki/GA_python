"""GA with independent A* as the fitness vs GA with RHCR as the fitness vs the sigmoid
surrogate GA (mNfesS), at 10-60 agents (2026-11-23).

A* = RHCR --solver ASTAR: every agent follows its own shortest path and collisions are
ignored, so the A* fitness is a congestion-free throughput.

Inputs (true throughput = PBS, RHCR seeds 1-5, 1000 steps, at the GA's target N; a failed run = 0)
  10/30/50: bench/data/step4/results.csv (RHCR GA, mNfes), bench/data/step4n/a{N}_sig, a{N}_astar
  20/40/60: bench/data/step4n/a{N}, a{N}_rhcr, a{N}_astar
  GA logs: result_astar_ga/astar_a{N}_s*, result_rhcr_ga/rhcr_a{N}_s* (30: result/out_pbs100_a30_seed*),
           result_multiN/mNfesS_a{N}_s*, result_multiN/mNfes_a{N}_s*

Outputs (bench/data/astar/)
  curve.csv  per N, variant, generation: mean truth over GA seeds, min, GA fitness, elapsed hours
  final.csv  per N, variant: final generation, truth per GA seed, mean, Welch p vs the sigmoid GA
  per_seed.csv  final truth of every GA run

Usage: python bench/analyze_astar.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench/data/astar")
NS = (10, 20, 30, 40, 50, 60)
# variant -> (run dir pattern, layout_id prefix); {N} is the fleet size
VARIANTS = {
    "ASTAR": ("result_astar_ga/astar_a{N}_s*", "ASTAR_{N}"),
    "RHCR": ("result_rhcr_ga/rhcr_a{N}_s*", "RHCR_{N}"),
    "mNfesS": ("result_multiN/mNfesS_a{N}_s*", "mNfesS_{N}"),
    "mNfes": ("result_multiN/mNfes_a{N}_s*", "mNfes_{N}"),
}


def pattern(variant, n):
    if variant == "RHCR" and n == 30:  # the original 30-agent RHCR GA runs (GA seeds 0-5)
        return "result/out_pbs100_a30_seed*", "RHCR"
    p, pre = VARIANTS[variant]
    return p.format(N=n), pre.format(N=n)


def truth(n):
    """layout_id -> mean throughput over RHCR seeds 1-5 at n agents (a failed run = 0)"""
    dirs = ["step4"] if n in (10, 30, 50) else []
    dirs += [f"step4n/a{n}", f"step4n/a{n}_rhcr", f"step4n/a{n}_sig", f"step4n/a{n}_astar"]
    frames = []
    for d in dirs:
        p = os.path.join(ROOT, "bench/data", d, "results.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p, dtype={"layout_id": str}))
    r = pd.concat(frames)
    r = r[(r.num_agents == n) & (r.solver == "PBS") & (r.target_step == 1000) & r.rhcr_seed.isin([1, 2, 3, 4, 5])].copy()
    r.loc[r.status != "ok", "throughput"] = 0.0
    r = r.drop_duplicates(["layout_id", "rhcr_seed"], keep="last")
    t = r.pivot_table(index="layout_id", columns="rhcr_seed", values="throughput", aggfunc="mean")
    return t[t.notna().sum(axis=1) == 5]


def runs(variant, n):
    pat, pre = pattern(variant, n)
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, pat))):
        log = os.path.join(d, "evolution_log.csv")
        m = re.search(r"_s(?:eed)?(\d+)$", d)
        if os.path.isdir(d) and m and os.path.exists(log):
            out[int(m.group(1))] = pd.read_csv(log)
    return out, pre


def main():
    os.makedirs(OUT, exist_ok=True)
    curve, final, per_seed = [], [], []
    for n in NS:
        t = truth(n).mean(axis=1)
        last = {}
        for v in VARIANTS:
            rs, pre = runs(v, n)
            if not rs:
                continue
            gens = sorted(set.intersection(*[set(df.generation) for df in rs.values()]))
            for g in gens:
                ids = {s: f"{pre}_s{s}_g{g}" for s in rs}
                if not all(i in t.index for i in ids.values()):
                    continue
                vals = np.array([t[i] for i in ids.values()])
                curve.append({"N": n, "variant": v, "generation": g, "n_ga_seeds": len(rs), "true": vals.mean(),
                              "true_min": vals.min(), "true_max": vals.max(),
                              "fitness": float(np.mean([-df.loc[df.generation == g, "best_fitness"].iloc[0] for df in rs.values()])),
                              "hours": float(np.mean([df.loc[df.generation == g, "time_seconds"].iloc[0] for df in rs.values()])) / 3600})
                last[v] = (g, {s: t[i] for s, i in ids.items()},
                           {s: -df.loc[df.generation == g, "best_fitness"].iloc[0] for s, df in rs.items()},
                           {s: df.loc[df.generation == g, "time_seconds"].iloc[0] / 3600 for s, df in rs.items()})
        ref = np.array(list(last["mNfesS"][1].values())) if "mNfesS" in last else None
        for v, (g, tv, fv, hv) in last.items():
            a = np.array(list(tv.values()))
            p = stats.ttest_ind(a, ref, equal_var=False).pvalue if ref is not None and v != "mNfesS" and len(a) > 1 else np.nan
            final.append({"N": n, "variant": v, "generation": g, "n_ga_seeds": len(a), "true": a.mean(),
                          "true_sd": a.std(ddof=1) if len(a) > 1 else np.nan, "true_min": a.min(),
                          "fitness": np.mean(list(fv.values())), "hours": np.mean(list(hv.values())),
                          "diff_vs_sigmoid": a.mean() - ref.mean() if ref is not None else np.nan, "p_vs_sigmoid": p})
            for s in tv:
                per_seed.append({"N": n, "variant": v, "ga_seed": s, "generation": g, "true": tv[s], "fitness": fv[s], "hours": hv[s]})
    curve, final = pd.DataFrame(curve), pd.DataFrame(final)
    curve.to_csv(os.path.join(OUT, "curve.csv"), index=False)
    final.to_csv(os.path.join(OUT, "final.csv"), index=False)
    pd.DataFrame(per_seed).to_csv(os.path.join(OUT, "per_seed.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(final.to_string(index=False))
    print(f"Saved: {OUT}/curve.csv, final.csv, per_seed.csv")


if __name__ == "__main__":
    main()
