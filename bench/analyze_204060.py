"""GA at fleet sizes the surrogates were not trained on (20 / 40 inside, 60 outside 10-50):
surrogate GA (mNfes, mNfesS = sigmoid output) vs GA with RHCR itself as the fitness.

Inputs
  result_multiN/{mNfes,mNfesS}_a{N}_s1-5   surrogate GA runs (AGENTS="20 40 60" bench/run_multiN_ga.sh)
  result_rhcr_ga/rhcr_a{N}_s*              RHCR GA (20: seeds 1-3; 40, 60: seed 1; stopped 2026-11-14 10:00)
  result_astar_ga/astar_a{N}_s1-5          GA with independent A* (collisions ignored) as the fitness
  bench/data/step4n/a{N}/results.csv       RHCR truth (seeds 1-5) of the surrogate GA checkpoint bests
                                           and of the neighbouring-N mNfes finals
  bench/data/step4n/a{N}_rhcr/results.csv  same for the RHCR GA checkpoint bests
  bench/data/step4n/a{N}_astar/results.csv same for the A* GA checkpoint bests

Outputs (bench/data/step4n/)
  summary_204060.csv  per N, variant, generation: true mean over GA seeds (failed run = 0),
                      GA fitness (prediction or 1-seed RHCR), truth on RHCR seed 1 and on seeds 2-5,
                      elapsed hours
  final_204060.csv    per N: final generation, the RHCR GA's last generation for every variant,
                      and the neighbouring-N mNfes finals
  ga_204060.png       truth (solid) and GA fitness (dashed) vs elapsed time (log) and vs generation

Usage: python bench/analyze_204060.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench/data/step4n")
NS = (20, 40, 60)
NEIGHBORS = {20: (10, 30), 40: (30, 50), 60: (50,)}
VARIANTS = {  # name -> (run dir pattern, label, color)
    "mNfes": ("result_multiN/mNfes_a{N}_s*", "予測（提案）", "#eb6834"),
    "mNfesS": ("result_multiN/mNfesS_a{N}_s*", "予測（シグモイド出力）", "#7a4fc9"),
    "RHCR": ("result_rhcr_ga/rhcr_a{N}_s*", "RHCR を評価に使う GA", "#2a78d6"),
    # independent A* (collisions ignored) as the fitness, bench/run_astar_ga.sh (2026-11-23)
    "ASTAR": ("result_astar_ga/astar_a{N}_s*", "A* を評価に使う GA", "#1baf7a"),
}


def truth(n):
    """layout_id x rhcr_seed throughput at n agents; a failed run counts as 0"""
    frames = []
    for d in (f"a{n}", f"a{n}_rhcr", f"a{n}_astar"):
        p = os.path.join(OUT, d, "results.csv")
        if os.path.exists(p):
            frames.append(pd.read_csv(p, dtype={"layout_id": str}))
    r = pd.concat(frames)
    r = r[(r.num_agents == n) & (r.solver == "PBS") & (r.target_step == 1000)].copy()
    r.loc[r.status != "ok", "throughput"] = 0.0
    return r.pivot_table(index="layout_id", columns="rhcr_seed", values="throughput", aggfunc="mean")


def runs(variant, n):
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, VARIANTS[variant][0].format(N=n)))):
        log = os.path.join(d, "evolution_log.csv")
        if os.path.isdir(d) and os.path.exists(log):
            out[int(re.search(r"_s(\d+)$", d).group(1))] = pd.read_csv(log)
    return out


def main():
    rows, finals = [], []
    for n in NS:
        t = truth(n)
        for v in VARIANTS:
            rs = runs(v, n)
            if not rs:
                continue
            gens = sorted(set.intersection(*[set(df.generation) for df in rs.values()]))
            for g in gens:
                ids = [f"{v}_{n}_s{s}_g{g}" for s in rs]
                if not all(i in t.index for i in ids):
                    continue
                sub = t.loc[ids]
                rows.append({"N": n, "variant": v, "generation": g, "n_ga_seeds": len(rs),
                             "true": sub.mean(axis=1).mean(), "true_min": sub.mean(axis=1).min(),
                             "true_seed1": sub[1].mean(), "true_seeds2_5": sub[[2, 3, 4, 5]].mean(axis=1).mean(),
                             "fitness": float(np.mean([-df.loc[df.generation == g, "best_fitness"].iloc[0]
                                                       for df in rs.values()])),
                             "hours": float(np.mean([df.loc[df.generation == g, "time_seconds"].iloc[0]
                                                     for df in rs.values()])) / 3600})
        for nb in NEIGHBORS[n]:
            ids = [i for i in t.index if i.startswith(f"mNfes_{nb}_") and i.endswith("_g499")]
            if ids:
                sub = t.loc[ids]
                finals.append({"N": n, "variant": f"mNfes_{nb} final", "generation": 499, "n_ga_seeds": len(ids),
                               "true": sub.mean(axis=1).mean(), "true_min": sub.mean(axis=1).min()})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "summary_204060.csv"), index=False)
    for n in NS:
        tn = table[table.N == n]
        rh = tn[tn.variant == "RHCR"]
        last_rhcr = int(rh.generation.max()) if not rh.empty else None
        for v in VARIANTS:
            tv = tn[tn.variant == v]
            if tv.empty:
                continue
            picks = [("final", int(tv.generation.max()))]
            if last_rhcr is not None and v != "RHCR":
                # same generation as the RHCR GA's last evaluated one (or the closest below)
                below = tv[tv.generation <= last_rhcr]
                if not below.empty:
                    picks.append(("at RHCR last gen", int(below.generation.max())))
            for label, g in picks:
                r = tv[tv.generation == g].iloc[0].to_dict()
                r["variant"] = f"{v} {label}"
                finals.append(r)
    final = pd.DataFrame(finals).sort_values(["N", "variant"])
    final.to_csv(os.path.join(OUT, "final_204060.csv"), index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
        print()
        print(final.to_string(index=False))
    plot(table)


def plot(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams["figure.facecolor"] = SURFACE
    fig, axes = plt.subplots(2, len(NS), figsize=(5 * len(NS), 8.4))
    for j, n in enumerate(NS):
        for i, x in enumerate(("hours", "generation")):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=8.5)
            for v, (_, label, color) in VARIANTS.items():
                tv = table[(table.N == n) & (table.variant == v)].sort_values("generation")
                if tv.empty:
                    continue
                ax.plot(tv[x], tv.true, color=color, lw=2, marker="o", ms=5, markeredgecolor=SURFACE,
                        label=f"{label}（{int(tv.n_ga_seeds.iloc[0])}本）")
                ax.plot(tv[x], tv.fitness, color=color, lw=1, ls="--", alpha=0.7)
            if x == "hours":
                ax.set_xscale("log")
                ax.set_xlabel("経過時間 [h]（対数）", color=INK2, fontsize=9)
                ax.set_title(f"{n}台{'（外挿）' if n > 50 else '（内挿）'}", loc="left", fontsize=11, color=INK)
            else:
                ax.set_xlabel("世代", color=INK2, fontsize=9)
            if j == 0:
                ax.set_ylabel("真値（実線）／ GA の評価値（破線）", color=INK2, fontsize=9)
            ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ga_204060.png"), dpi=150)
    print(f"Saved: {OUT}/summary_204060.csv, final_204060.csv, ga_204060.png")


if __name__ == "__main__":
    main()
