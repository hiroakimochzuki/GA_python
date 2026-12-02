"""Step 4: compare mutation variants (B0 random, B1, B2, B2r) of the surrogate GA.

  layouts  collect the best layout of every run at checkpoint generations into
           <out_dir>/layouts.csv (+ meta.json), ready for
           `build_benchmark.py evaluate --out_dir <out_dir>`
  report   predicted (surrogate) and true (RHCR) throughput per variant and
           checkpoint, wall-clock time, and convergence plots

Example:
  python bench/analyze_step4.py layouts --out_dir bench/data/step4
  python bench/build_benchmark.py evaluate --out_dir bench/data/step4 --agents 10 30 50
  python bench/analyze_step4.py report --out_dir bench/data/step4
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# variant -> glob of its run directories (B0 are the Step 2 surrogate runs)
RUNS = {
    "B0": "result_step2/sur30_s*",
    "B1": "result_step4/B1_s*",
    "B2": "result_step4/B2_s*",
    "B2r": "result_step4/B2r_s*",
    # Strength matched to B0 (pm_pose 0.16, bench/run_step4b.sh)
    "B2m": "result_step4/B2m_s*",
    "B2rm": "result_step4/B2rm_s*",
    # Step 5: random mutation (= B0) with Stage 2 retrained on GA-region data (bench/run_step5_ga.sh)
    "S5h": "result_step5/ga_s5_huber_s*",
    "S5ft": "result_step5/ga_s5_huber_ft_s*",
    # Stage 2 trained with a ranking loss (Step 3 models, bench/run_step3_ga.sh);
    # R_huber = same training script with Huber, the loss-only baseline
    "R_huber": "result_step3ga/ga_s3_huber_s*",
    "R_toprank": "result_step3ga/ga_s3_toprank_rand_s*",
    "R_listnet": "result_step3ga/ga_s3_listnet_s*",
    "R5_listnet": "result_step3ga/ga_s5_listnet_s*",
    # Stage 2 learns eta = throughput / free-flow bound (idea 1, bench/run_eta_ga.sh);
    # compare E_huber with R_huber, E5_huber with S5h, E_ft with S5ft
    "E_huber": "result_eta/ga_eta_huber_s*",
    "E5_huber": "result_eta/ga_eta_s5_huber_s*",
    "E_ft": "result_eta/ga_eta_huber_ft_s*",
    # Stage 2 with the number of agents as an input (mN_cond), objective at 10/30/50 agents
    "mN10": "result_multiN/mN_a10_s*",
    "mN30": "result_multiN/mN_a30_s*",
    "mN50": "result_multiN/mN_a50_s*",
    # Same, Stage 2 = mN2_cond (trained on the ~10k CNN training layouts + GA region at 10/30/50 agents)
    "mN2_10": "result_multiN/mN2_a10_s*",
    "mN2_30": "result_multiN/mN2_a30_s*",
    "mN2_50": "result_multiN/mN2_a50_s*",
    # Same, Stage 2 = mN2_film (N also modulates the CNN features)
    "mNf_10": "result_multiN/mNf_a10_s*",
    "mNf_30": "result_multiN/mNf_a30_s*",
    "mNf_50": "result_multiN/mNf_a50_s*",
    # Same, Stage 2 = mNf_eta (eta = throughput / (N / d) at 10/30/50 agents, FiLM;
    # Stage 1 = filtered, N-blind; bench/run_multiN_ga.sh mNf_eta mNfe, 2026-11-08)
    "mNfe_10": "result_multiN/mNfe_a10_s*",
    "mNfe_30": "result_multiN/mNfe_a30_s*",
    "mNfe_50": "result_multiN/mNfe_a50_s*",
    # Stage 1 = s1N (takes N, FiLM; trained on the 10/30/50-agent heatmaps, 2026-11-08)
    #   mNfes: Stage 2 = mNf_eta_s1N (eta target)      <- proposal
    #   mNfs : Stage 2 = mNf_s1N (throughput target)
    #   mNfes0: Stage 1 = s1N_nofilm (same labels, N ignored), Stage 2 = mNf_eta_s1N0
    "mNfes_10": "result_multiN/mNfes_a10_s*",
    "mNfes_30": "result_multiN/mNfes_a30_s*",
    "mNfes_50": "result_multiN/mNfes_a50_s*",
    "mNfs_10": "result_multiN/mNfs_a10_s*",
    "mNfs_30": "result_multiN/mNfs_a30_s*",
    "mNfs_50": "result_multiN/mNfs_a50_s*",
    "mNfes0_10": "result_multiN/mNfes0_a10_s*",
    "mNfes0_30": "result_multiN/mNfes0_a30_s*",
    "mNfes0_50": "result_multiN/mNfes0_a50_s*",
    # Same GA at fleet sizes the models were not trained on (2026-11-13,
    # AGENTS="20 40 60" bench/run_multiN_ga.sh): 20/40 inside, 60 outside the 10-50 range;
    # mNfesS = Stage 2 with the sigmoid output (mNf_etaS_s1N)
    "mNfes_20": "result_multiN/mNfes_a20_s*",
    "mNfes_40": "result_multiN/mNfes_a40_s*",
    "mNfes_60": "result_multiN/mNfes_a60_s*",
    "mNfesS_20": "result_multiN/mNfesS_a20_s*",
    "mNfesS_40": "result_multiN/mNfesS_a40_s*",
    "mNfesS_60": "result_multiN/mNfesS_a60_s*",
    # Same sigmoid model at the trained fleet sizes (2026-11-23, for the A* GA comparison)
    "mNfesS_10": "result_multiN/mNfesS_a10_s*",
    "mNfesS_30": "result_multiN/mNfesS_a30_s*",
    "mNfesS_50": "result_multiN/mNfesS_a50_s*",
    # Multi-N objective (option 2, bench/run_multiN_mix_ga.sh): mN2_film scored at
    # 10/30/50 agents, mean or worst case of pred_N / ref_N
    "mix_mean": "result_multiN/mix_mean_s*",
    "mix_min": "result_multiN/mix_min_s*",
    # mNfes + Stage 2 updated during the GA (src/online_update.py, bench/run_online_ga.sh,
    # every 25 generations: RHCR labels of the 8 best predicted + 4 random individuals, RHCR seed 101)
    "mNfo_10": "result_online/mNfo_a10_s*",
    "mNfo_30": "result_online/mNfo_a30_s*",
    "mNfo_50": "result_online/mNfo_a50_s*",
    # Same, but labelled individuals keep the prediction as fitness (--online_update_keep_prediction):
    # with mNfo the 1-run RHCR label became the fitness and lucky labels stayed as elites
    "mNfok_10": "result_online/mNfok_a10_s*",
    "mNfok_30": "result_online/mNfok_a30_s*",
    "mNfok_50": "result_online/mNfok_a50_s*",
    # GA with RHCR itself as the fitness (PBS, 30 agents, 1000 steps, one RHCR
    # run per layout, RHCR seed 0 = 1), same GA settings, GA seeds 0-5 (2026-10-20/21)
    "RHCR": "result/out_pbs100_a30_seed*",
    # Same at 10 agents, GA seeds 1-5 (bench/run_rhcr_ga.sh 10, 2026-11-09)
    "RHCR_10": "result_rhcr_ga/rhcr_a10_s*",
    # Same at 50 agents, GA seed 1 only, 25 workers (bash bench/run_rhcr_ga.sh 50 25 1, 2026-11-09)
    "RHCR_50": "result_rhcr_ga/rhcr_a50_s*",
    # Same at 20 (GA seeds 1-3, 3 workers each), 40 and 60 agents (GA seed 1, 8 / 9 workers),
    # stopped at 2026-11-14 10:00 (24 h budget): compare with mNfes_20/40/60 (2026-11-13)
    "RHCR_20": "result_rhcr_ga/rhcr_a20_s*",
    "RHCR_40": "result_rhcr_ga/rhcr_a40_s*",
    "RHCR_60": "result_rhcr_ga/rhcr_a60_s*",
    # GA with independent A* as the fitness (RHCR --solver ASTAR: every agent follows its own
    # shortest path, collisions ignored), same GA settings, GA seeds 1-5 (bench/run_astar_ga.sh, 2026-11-23)
    "ASTAR_10": "result_astar_ga/astar_a10_s*",
    "ASTAR_30": "result_astar_ga/astar_a30_s*",
    "ASTAR_50": "result_astar_ga/astar_a50_s*",
    "ASTAR_20": "result_astar_ga/astar_a20_s*",
    "ASTAR_40": "result_astar_ga/astar_a40_s*",
    "ASTAR_60": "result_astar_ga/astar_a60_s*",
}
CHECKPOINTS = [10, 25, 50, 100, 200, 300, 400, 499]


def read_runs(variants=None):
    """{(variant, seed): evolution log DataFrame}, optionally only some variants"""
    runs = {}
    for variant, pattern in RUNS.items():
        if variants and variant not in variants:
            continue
        for d in sorted(glob.glob(os.path.join(PROJECT_ROOT, pattern))):
            log = os.path.join(d, "evolution_log.csv")
            if not os.path.exists(log):
                continue
            seed = int(re.search(r"_s(?:eed)?(\d+)$", d).group(1))
            df = pd.read_csv(log)
            df["pred_throughput"] = -df.best_fitness
            runs[(variant, seed)] = df
    return runs


def cmd_layouts(args):
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "bench/data/v1/meta.json")) as f:
        meta = json.load(f)
    meta["command"] = "bench/analyze_step4.py layouts"
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    rows = []
    for (variant, seed), df in read_runs(args.variants).items():
        for gen in args.checkpoints:
            row = df[df.generation == gen]
            if row.empty:
                continue
            rows.append({"layout_id": f"{variant}_s{seed}_g{gen}", "source": variant,
                         "group_id": f"S4:{variant}", "parent_id": "", "origin": f"{variant}_s{seed}/gen{gen}",
                         "genes": row.best_genes.iloc[0].strip()})
    with open(os.path.join(args.out_dir, "layouts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} layouts -> {args.out_dir}/layouts.csv")


def cmd_report(args):
    runs = read_runs(args.variants)
    res = pd.read_csv(os.path.join(args.out_dir, "results.csv"), dtype={"layout_id": str})
    res = res[res.target_step == 1000].copy()
    res.loc[res.status != "ok", "throughput"] = 0.0  # a failed run delivers nothing
    truth = res.groupby(["layout_id", "num_agents"]).throughput.mean().unstack()

    rows = []
    for (variant, seed), df in runs.items():
        for gen in args.checkpoints:
            r = df[df.generation == gen]
            if r.empty:
                continue
            lid = f"{variant}_s{seed}_g{gen}"
            row = {"variant": variant, "seed": seed, "generation": gen,
                   "pred30": r.pred_throughput.iloc[0], "time_s": r.time_seconds.iloc[0]}
            for n in truth.columns:
                row[f"true{n}"] = truth.at[lid, n] if lid in truth.index else np.nan
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.out_dir, "step4_runs.csv"), index=False)

    agg = table.groupby(["variant", "generation"]).agg(["mean", "std"])
    agg = agg.drop(columns="seed", level=0)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(os.path.join(args.out_dir, "step4_summary.csv"))
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(agg.to_string())

    configs = {}
    for variant, pattern in RUNS.items():
        for d in sorted(glob.glob(os.path.join(PROJECT_ROOT, pattern))):
            path = os.path.join(d, "run_config.json")
            if os.path.exists(path):
                with open(path) as f:
                    c = json.load(f)
                configs.setdefault(variant, []).append((c.get("elapsed_seconds"), c.get("guide_seconds", 0.0)))
    print("\nWall-clock per run (s): mean elapsed / mean guided-offspring time")
    for variant, v in configs.items():
        v = np.array(v, dtype=float)
        print(f"  {variant}: {v[:, 0].mean():.0f} / {v[:, 1].mean():.0f}  (n={len(v)})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for variant in RUNS:
        logs = [df for (v, _), df in runs.items() if v == variant]
        if not logs:
            continue
        curves = np.stack([df.pred_throughput.values[:500] for df in logs if len(df) >= 500])
        gens = np.arange(curves.shape[1])
        m, s = curves.mean(0), curves.std(0)
        axes[0].plot(gens, m, label=f"{variant} (n={len(curves)})")
        axes[0].fill_between(gens, m - s, m + s, alpha=0.15)
        t = table[table.variant == variant].groupby("generation").true30
        axes[1].errorbar(t.mean().index, t.mean().values, yerr=t.std().values, marker="o", ms=3,
                         capsize=2, label=variant)
    axes[0].set_xlabel("generation")
    axes[0].set_ylabel("best predicted throughput (surrogate, 30 agents)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("generation")
    axes[1].set_ylabel("true throughput of that best (RHCR, 30 agents)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(args.out_dir, "step4_convergence.png")
    fig.savefig(out, dpi=130)
    print(f"\nSaved: {args.out_dir}/step4_runs.csv, step4_summary.csv, step4_convergence.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("layouts", cmd_layouts), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/step4"))
        p.add_argument("--checkpoints", type=int, nargs="+", default=CHECKPOINTS)
        p.add_argument("--variants", nargs="+", default=None, help="Only these variants (default: all)")
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
