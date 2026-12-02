"""One-way aisles: compare the GAs of the plan (CHANGELOG 2026-10-30).

  layouts  best layout (and its directions) of every new GA run at the
           checkpoint generations -> <out_dir>/layouts.csv, ready for
           `build_benchmark.py evaluate --out_dir <out_dir> --agents 10 30 50 --seeds 1 2 3 4 5`
  report   true throughput (RHCR seeds 2-5, so the RHCR GAs' own seed 1 is
           left out), RHCR solver time of the best layouts, GA wall-clock time;
           tables, paired tests and figures in <out_dir>

Two-way GAs (RHCR0 = the RHCR-only GA, B0, S5ft) take their truth from
bench/data/step4, where their checkpoints are already evaluated.
"""

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# variant -> (run dir glob, label, color, evaluation); checkpoint truth of the
# first three lives in bench/data/step4 under the step4 variant name
RUNS = {
    "RHCR0": ("result/out_pbs100_a30_seed*", "⓪ RHCR・両方向", "#0b0b0b", "RHCR"),
    "rule5": ("result_oneway/rhcr_rule5_s*", "⑤ RHCR・固定ルール", "#2a78d6", "RHCR"),
    "rulegene": ("result_oneway/rhcr_rulegene_s*", "①' RHCR・ルールも探索", "#eb6834", "RHCR"),
    "B0": ("result_step2/sur30_s*", "⑥ B0（filtered）・両方向", "#898781", "モデル"),
    "S5ft": ("result_step5/ga_s5_huber_ft_s*", "⑥ S5ft・両方向", "#6250d6", "モデル"),
    "rule3": ("result_oneway/sur_rule3_s*", "③ モデル・固定ルール", "#1baf7a", "モデル"),
    "search": ("result_oneway/sur_search_s*", "②' モデル・向きを局所探索", "#eda100", "モデル"),
    "propose": ("result_oneway/sur_propose_s*", "④' モデル・提案＋局所探索", "#e87ba4", "モデル"),
}
STEP4_NAME = {"RHCR0": "RHCR", "B0": "B0", "S5ft": "S5ft"}
# The RHCR GAs log no directions when the best is a cache hit, so their
# directions are rebuilt from the rule (the rule is deterministic)
RHCR_RULE = {"rule5": "rule:frac=0.25,min_len=3,phase_h=0,phase_v=0,axes=hv", "rulegene": "genes"}
CHECKPOINTS = [10, 25, 50, 100, 200, 300, 400, 499]
TRUTH_SEEDS = [2, 3, 4, 5]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


def runs():
    """[(variant, seed, run_dir)] with a finished evolution log."""
    out = []
    for v, (pattern, *_rest) in RUNS.items():
        for d in sorted(glob.glob(os.path.join(PROJECT_ROOT, pattern))):
            if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "evolution_log.csv")):
                continue
            seed = int(re.search(r"_s(?:eed)?(\d+)$", d).group(1))
            out.append((v, seed, d))
    return out


def cmd_layouts(args):
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "bench/data/step4/meta.json")) as f:
        meta = json.load(f)
    meta["command"] = "bench/analyze_oneway.py layouts"
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    from bench.build_benchmark import build_layout_info
    from src import facility
    from src.direction import apply_spec, rule_spec
    from src.ga import decode_dir_genes
    facilities = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])
    rows = []
    for v, seed, d in runs():
        if v in STEP4_NAME:
            continue
        log = pd.read_csv(os.path.join(d, "evolution_log.csv"))
        dpath = os.path.join(d, "directions_log.csv")
        if not os.path.exists(dpath):
            continue
        dirs = pd.read_csv(dpath, keep_default_na=False)
        rule = RHCR_RULE.get(v)
        for gen in CHECKPOINTS:
            r = log[log.generation == gen]
            if r.empty or not (dirs.generation == gen).any():
                continue
            all_genes = [int(g) for g in r.best_genes.iloc[0].split()]
            genes = [str(g) for g in all_genes[:36]]
            if rule == "genes":
                spec = rule_spec(decode_dir_genes(all_genes[36:]))
            elif rule is not None:
                spec = rule
            else:
                spec = dirs[dirs.generation == gen].directions.iloc[0]
            info = apply_spec(build_layout_info(facilities, flow, [int(g) for g in genes]), spec)
            rows.append({"layout_id": f"{v}_s{seed}_g{gen}", "source": v, "group_id": f"OW:{v}", "parent_id": "",
                         "origin": f"{os.path.relpath(d, PROJECT_ROOT)}/gen{gen}", "genes": " ".join(genes),
                         "directions": spec, "n_one_way": info.get("n_one_way", 0)})
    with open(os.path.join(args.out_dir, "layouts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} layouts -> {args.out_dir}/layouts.csv")


def cmd_report(args):
    s4 = pd.read_csv(os.path.join(PROJECT_ROOT, "bench/data/step4/results.csv"), dtype={"layout_id": str})
    ow = pd.read_csv(os.path.join(args.out_dir, "results.csv"), dtype={"layout_id": str})
    res = pd.concat([s4, ow])
    res = res[(res.target_step == 1000) & res.rhcr_seed.isin(TRUTH_SEEDS)].copy()
    res.loc[res.status != "ok", "throughput"] = 0.0
    truth = res.groupby(["layout_id", "num_agents"]).agg(tp=("throughput", "mean"), solver=("total_runtime", "mean"))

    n_one_way = pd.read_csv(os.path.join(args.out_dir, "layouts.csv")).set_index("layout_id").n_one_way
    rows = []
    for v, seed, d in runs():
        log = pd.read_csv(os.path.join(d, "evolution_log.csv"))
        for gen in CHECKPOINTS:
            r = log[log.generation == gen]
            if r.empty:
                continue
            lid = f"{STEP4_NAME.get(v, v)}_s{seed}_g{gen}"
            row = {"variant": v, "seed": seed, "generation": gen, "fitness": -r.best_fitness.iloc[0],
                   "hours": r.time_seconds.iloc[0] / 3600,
                   "n_one_way": n_one_way.get(lid, 0)}
            for n in (10, 30, 50):
                if (lid, n) in truth.index:
                    row[f"true{n}"] = truth.at[(lid, n), "tp"]
                    row[f"solver{n}"] = truth.at[(lid, n), "solver"]
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out_dir, "oneway_runs.csv"), index=False)

    final = t[t.generation == 499]
    cols = ["true10", "true30", "true50", "solver10", "solver30", "solver50", "hours", "n_one_way", "fitness"]
    summ = final.groupby("variant")[cols].agg(["mean", "std", "count"])
    summ = summ.reindex([v for v in RUNS if v in summ.index])
    summ.to_csv(os.path.join(args.out_dir, "oneway_summary.csv"))
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(summ.xs("mean", axis=1, level=1).to_string())
        print(summ.xs("std", axis=1, level=1)[["true10", "true30", "true50"]].to_string())

    from scipy import stats
    pairs = [("rule5", "RHCR0"), ("rulegene", "RHCR0"), ("rulegene", "rule5"), ("rule3", "S5ft"), ("rule3", "B0"),
             ("search", "rule3"), ("search", "S5ft"), ("propose", "search"), ("propose", "rule3")]
    out = []
    piv = final.pivot(index="seed", columns="variant")
    for a, b in pairs:
        for n in (10, 30, 50):
            c = f"true{n}"
            if a not in piv[c] or b not in piv[c]:
                continue
            x = piv[c][[a, b]].dropna()
            if len(x) < 2:
                continue
            dlt = x[a] - x[b]
            out.append({"a": a, "b": b, "agents": n, "n": len(x), "diff": dlt.mean(), "wins": int((dlt > 0).sum()),
                        "p": stats.ttest_rel(x[a], x[b]).pvalue})
    tests = pd.DataFrame(out)
    tests.to_csv(os.path.join(args.out_dir, "paired_tests.csv"), index=False)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(tests.to_string(index=False))
    figures(t, args.out_dir)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def figures(t, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["figure.facecolor"] = SURFACE
    order = [v for v in RUNS if v in set(t.variant)]
    final = t[t.generation == 499]
    rng = np.random.default_rng(0)

    def legend(fig, ncol=4):
        handles = [plt.Line2D([], [], color=RUNS[v][2], lw=2.5) for v in order]
        fig.legend(handles, [RUNS[v][1] for v in order], loc="lower center", ncol=ncol, fontsize=8.5,
                   frameon=False, labelcolor=INK2)

    # fig1: final truth per variant at 10/30/50
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, n in zip(axes, (10, 30, 50)):
        style_axes(ax)
        for i, v in enumerate(order):
            y = final[final.variant == v][f"true{n}"].dropna().values
            if not len(y):
                continue
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=20, color=RUNS[v][2], alpha=0.55,
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
            ax.hlines(y.mean(), i - 0.25, i + 0.25, color=RUNS[v][2], lw=2.5, zorder=4)
            ax.text(i + 0.28, y.mean(), f"{y.mean():.3f}", fontsize=7, color=INK2, va="center")
        ax.axvline(2.5, color=AXIS, lw=0.8)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([RUNS[v][1].split(" ")[0] for v in order], fontsize=9, color=INK2)
        ax.set_title(f"{n}台", color=INK, fontsize=10.5, loc="left")
    axes[0].set_ylabel("真のスループット（RHCR シード2〜5の平均）", color=INK2, fontsize=9)
    legend(fig)
    fig.suptitle("30台で最適化した GA の最終世代の最良レイアウト（点＝GA のシード、線＝平均。縦線の左は RHCR で評価する GA）",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "fig1_final.png"), dpi=140)

    # fig2: truth at 30 agents vs GA wall-clock time
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    style_axes(ax)
    for v in order:
        m = t[t.variant == v].groupby("generation")[["hours", "true30"]].mean().dropna()
        ax.plot(m.hours, m.true30, color=RUNS[v][2], lw=2, marker="o", ms=4,
                linestyle="--" if RUNS[v][3] == "RHCR" else "-", label=RUNS[v][1])
    ax.set_xscale("log")
    ax.set_xlabel("GA の経過時間（時間、対数）", color=INK2, fontsize=9)
    ax.set_ylabel("その時点の最良レイアウトの真値（30台）", color=INK2, fontsize=9)
    ax.set_title("真のスループットと計算時間（GA のシードの平均。破線は RHCR で評価する GA）", color=INK, fontsize=11, loc="left")
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_time.png"), dpi=140)

    # fig3: RHCR solver time of the final layouts
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, n in zip(axes, (10, 30, 50)):
        style_axes(ax)
        for i, v in enumerate(order):
            y = final[final.variant == v][f"solver{n}"].dropna().values
            if not len(y):
                continue
            ax.bar(i, y.mean(), width=0.6, color=RUNS[v][2], zorder=3)
            ax.text(i, y.mean(), f"{y.mean():.1f}", fontsize=7.5, color=INK2, ha="center", va="bottom")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([RUNS[v][1].split(" ")[0] for v in order], fontsize=9, color=INK2)
        ax.set_title(f"{n}台", color=INK, fontsize=10.5, loc="left")
    axes[0].set_ylabel("RHCR（PBS）の計算時間（秒／1回、1000ステップ）", color=INK2, fontsize=9)
    legend(fig)
    fig.suptitle("最終世代の最良レイアウトを RHCR で評価したときの計算時間", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "fig3_solver_time.png"), dpi=140)
    print(f"Saved figures in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("layouts", cmd_layouts), ("report", cmd_report)):
        p = sub.add_parser(name)
        p.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/oneway_final"))
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
