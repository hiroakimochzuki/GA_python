"""Idea 1: GA with Stage 2 that learns eta = throughput / free-flow bound
(bench/run_eta_ga.sh). Compares each eta model with the throughput model
trained on the same data, and places the layouts on the (distance, eta) plane:
throughput = N / d * eta, so the classical FLP term d (mean Induct-Eject BFS
distance, src/flow_cost.py) and the congestion efficiency eta are its two axes.

Needs the GA bests evaluated by RHCR (bench/data/step4/results.csv):
  python bench/analyze_step4.py layouts --out_dir bench/data/step4
  python bench/build_benchmark.py evaluate --out_dir bench/data/step4 --agents 10 30 50 --seeds 1 2 3 4 5
  python bench/analyze_eta.py

Writes, into --out_dir (default bench/data/eta):
  runs.csv              per run and checkpoint: predicted / true throughput, d, eta
  summary.csv           final generation, mean and std over GA seeds
  paired_tests.csv      eta model - throughput model, paired over GA seeds
  fig1_final.png        true throughput of the final best at 10/30/50 agents
  fig2_convergence.png  true throughput (30 agents) of the best so far vs generation
  fig3_plane.png        the (d, eta) plane at 30 agents with iso-throughput lines
  fig4_bias.png         predicted - true throughput (30 agents) vs generation
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.facility as facility
from analyze_step4 import CHECKPOINTS, read_runs
from build_benchmark import build_layout_info, str_to_genes
from src.flow_cost import flow_costs

# (eta variant, throughput variant trained on the same data, group label)
PAIRS = [
    ("E_huber", "R_huber", "学習データのみ\n（s3_huber）"),
    ("E5_huber", "S5h", "＋GA の領域のデータ\n（s5_huber）"),
    ("E_ft", "S5ft", "＋GA の領域で fine-tune\n（s5_huber_ft）"),
]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"
C_THR, C_ETA, C_B0, C_FLP, C_BG = "#2a78d6", "#eb6834", "#898781", "#1baf7a", "#c3c2b7"
N_AGENTS = 30


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def truth_of(bench_dir):
    """{num_agents: Series layout_id -> mean throughput over RHCR seeds} (1000 steps, failed run = 0)"""
    res = pd.read_csv(os.path.join(bench_dir, "results.csv"), dtype={"layout_id": str})
    res = res[(res.solver == "PBS") & (res.target_step == 1000)].copy()
    res.loc[res.status != "ok", "throughput"] = 0.0
    return res.groupby(["layout_id", "num_agents"]).throughput.mean().unstack()


def distances(genes_list, facilities, flow):
    """uniform_sp (mean Induct-Eject BFS distance) of gene strings"""
    out = []
    for g in genes_list:
        info = build_layout_info(facilities, flow, str_to_genes(g))
        out.append(flow_costs(info)["uniform_sp"] if info is not None else np.nan)
    return np.array(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step4_dir", default=os.path.join(PROJECT_ROOT, "bench/data/step4"))
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/eta"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(PROJECT_ROOT, "bench/data/v1/meta.json")) as f:
        meta = json.load(f)["args"]
    facilities = facility.load_facilities_from_file(meta["facilities"])
    flow = facility.load_flow_pair_from_file(meta["flows"])

    variants = ["B0"] + [v for pair in PAIRS for v in pair[:2]]
    runs = read_runs(variants)
    truth = truth_of(args.step4_dir)
    rows = []
    for (variant, seed), df in runs.items():
        for gen in CHECKPOINTS:
            r = df[df.generation == gen]
            if r.empty:
                continue
            lid = f"{variant}_s{seed}_g{gen}"
            row = {"variant": variant, "seed": seed, "generation": gen, "layout_id": lid,
                   "genes": r.best_genes.iloc[0].strip(), "pred30": r.pred_throughput.iloc[0],
                   "time_s": r.time_seconds.iloc[0]}
            for n in (10, 30, 50):
                row[f"true{n}"] = truth.at[lid, n] if lid in truth.index and n in truth.columns else np.nan
            rows.append(row)
    table = pd.DataFrame(rows)
    table["dist"] = distances(table.genes, facilities, flow)
    table["eta_true30"] = table.true30 / (N_AGENTS / table.dist)
    table["eta_pred30"] = table.pred30 / (N_AGENTS / table.dist)
    table["bias30"] = table.pred30 - table.true30
    table.drop(columns="genes").to_csv(os.path.join(args.out_dir, "runs.csv"), index=False)

    final = table[table.generation == 499]
    cols = ["pred30", "true10", "true30", "true50", "bias30", "dist", "eta_true30", "time_s"]
    summary = final.groupby("variant")[cols].agg(["mean", "std"]).reindex(variants)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary["n_seeds"] = final.groupby("variant").seed.nunique()
    summary.to_csv(os.path.join(args.out_dir, "summary.csv"))
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(summary.to_string())

    tests = []
    for gen in CHECKPOINTS:
        d = table[table.generation == gen].pivot(index="seed", columns="variant")
        for a, b in [(e, t) for e, t, _ in PAIRS] + [(e, "B0") for e, _, _ in PAIRS]:
            for col in ("true10", "true30", "true50", "dist", "eta_true30"):
                if a not in d[col] or b not in d[col]:
                    continue
                x, y = d[col][a], d[col][b]
                ok = x.notna() & y.notna()
                if ok.sum() < 2:
                    continue
                tests.append({"generation": gen, "metric": col, "variant": a, "baseline": b, "n": int(ok.sum()),
                              "diff": (x[ok] - y[ok]).mean(), "wins": int((x[ok] > y[ok]).sum()),
                              "p": stats.ttest_rel(x[ok], y[ok]).pvalue})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(args.out_dir, "paired_tests.csv"), index=False)
    if not tests.empty:
        with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
            print("\nFinal generation, paired over GA seeds:")
            print(tests[(tests.generation == 499) & tests.metric.str.startswith("true")].to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["figure.facecolor"] = SURFACE
    rng = np.random.default_rng(0)

    # fig1: final generation, one group per training data, throughput vs eta target side by side
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
    groups = [("B0", None, "B0\n（filtered）")] + [(t, e, label) for e, t, label in PAIRS]
    for ax, n in zip(axes, (10, 30, 50)):
        style_axes(ax)
        for i, (thr, eta, _) in enumerate(groups):
            for v, dx, color in ((thr, -0.18 if eta else 0.0, C_B0 if thr == "B0" else C_THR), (eta, 0.18, C_ETA)):
                if v is None:
                    continue
                y = final[final.variant == v][f"true{n}"].dropna().values
                if not len(y):
                    continue
                ax.scatter(i + dx + rng.uniform(-0.06, 0.06, len(y)), y, s=22, color=color, alpha=0.55,
                           edgecolor=SURFACE, linewidth=0.8, zorder=3)
                ax.hlines(y.mean(), i + dx - 0.13, i + dx + 0.13, color=color, lw=2.5, zorder=4)
                ax.text(i + dx, y.max() + 0.004 * n / 10, f"{y.mean():.3f}", fontsize=7, color=INK2,
                        ha="center", va="bottom", zorder=5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[2] for g in groups], fontsize=7.5, color=INK2)
        ax.set_title(f"{n}台" + ("（最適化した台数）" if n == N_AGENTS else ""), color=INK, fontsize=10.5, loc="left")
    axes[0].set_ylabel("真のスループット（RHCR、シード5本の平均）", color=INK2, fontsize=9)
    handles = [plt.Line2D([], [], color=c, lw=2.5) for c in (C_B0, C_THR, C_ETA)]
    fig.legend(handles, ["B0（既存）", "スループットを学習", "η を学習（提案：上限 × η）"], loc="lower center",
               ncol=3, fontsize=8.5, frameon=False, labelcolor=INK2)
    fig.suptitle("30台の GA：最終世代の最良レイアウトの真値（点＝GA のシード、線＝平均）",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(args.out_dir, "fig1_final.png"), dpi=140)

    # fig2: convergence of the true throughput, one panel per training data
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), sharey=True)
    for ax, (eta, thr, label) in zip(axes, PAIRS):
        style_axes(ax)
        for v, color, name in (("B0", C_B0, "B0"), (thr, C_THR, "スループット"), (eta, C_ETA, "η（提案）")):
            m = table[table.variant == v].groupby("generation").true30.mean().dropna()
            if len(m):
                ax.plot(m.index, m.values, color=color, lw=2, marker="o", ms=4, label=name)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100, 200, 499])
        ax.set_xticklabels(["10", "25", "50", "100", "200", "499"])
        ax.set_xlabel("世代", color=INK2, fontsize=9)
        ax.set_title(label.replace("\n", " "), color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("その世代の最良レイアウトの真値（30台）", color=INK2, fontsize=9)
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK2)
    fig.suptitle("真のスループットの推移（GA のシード5本の平均）", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(args.out_dir, "fig2_convergence.png"), dpi=140)

    # fig3: the (d, eta) plane at 30 agents. Iso-throughput curves are rays eta = T d / N.
    fig, ax = plt.subplots(figsize=(8, 5.6))
    style_axes(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    v1 = pd.read_csv(os.path.join(PROJECT_ROOT, "bench/data/v1/flp/flp_costs.csv"), dtype={"layout_id": str})
    v1 = v1.set_index("layout_id").join(truth_of(os.path.join(PROJECT_ROOT, "bench/data/v1"))[N_AGENTS].rename("t"))
    v1 = v1[np.isfinite(v1.uniform_sp) & v1.t.notna()]
    ax.scatter(v1.uniform_sp, v1.t / (N_AGENTS / v1.uniform_sp), s=7, color=C_BG, alpha=0.5, lw=0,
               label=f"ベンチマーク v1（{len(v1)}個）", zorder=2)
    a2_dir = os.path.join(PROJECT_ROOT, "bench/data/a2")
    a2 = pd.read_csv(os.path.join(a2_dir, "layouts.csv"), dtype=str, keep_default_na=False)
    a2 = a2[a2.layout_id.str.contains("flp")].copy()
    if len(a2):
        a2["dist"] = distances(a2.genes, facilities, flow)
        a2["t"] = truth_of(a2_dir)[N_AGENTS].reindex(a2.layout_id).values
        ax.scatter(a2.dist, a2.t / (N_AGENTS / a2.dist), s=40, marker="s", color=C_FLP, edgecolor=SURFACE,
                   linewidth=1.5, label="FLP（距離の最小化）の GA", zorder=4)
    for v, color, name, marker in (("B0", C_B0, "B0", "o"), ("S5ft", C_THR, "s5_huber_ft（スループット）", "o"),
                                   ("E_ft", C_ETA, "eta_huber_ft（η、提案）", "D"),
                                   ("E5_huber", C_ETA, "eta_s5_huber（η、提案）", "^")):
        f = final[(final.variant == v) & final.true30.notna()]
        if len(f):
            ax.scatter(f.dist, f.eta_true30, s=46, marker=marker, color=color, edgecolor=SURFACE, linewidth=1.5,
                       label=f"{name} の GA", zorder=5)
    xmin, xmax = 7.8, max(16.0, float(np.nanpercentile(v1.uniform_sp, 99)))
    xs = np.array([xmin, xmax])
    for t in (0.5, 1.0, 1.5, 2.0, 2.5, 2.75):
        ys = t * xs / N_AGENTS
        ax.plot(xs, ys, color=AXIS, lw=0.9, ls="--", zorder=1)
        x_lab = min(xmax, N_AGENTS * 1.08 / t)  # where the ray leaves the top of the plot
        ax.text(x_lab, t * x_lab / N_AGENTS, f"T={t:g}", fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("平均の搬送距離 d̄（Induct–Eject の最短距離の平均、古典的な FLP の項）", color=INK2, fontsize=9)
    ax.set_ylabel(f"渋滞効率 η ＝ 真のスループット ÷ 上限 {N_AGENTS}/d̄", color=INK2, fontsize=9)
    ax.set_title(f"距離と渋滞効率の平面（{N_AGENTS}台）：破線はスループットが等しい線", color=INK, fontsize=11.5,
                 loc="left")
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig3_plane.png"), dpi=140)

    # fig4: prediction bias along the run
    fig, ax = plt.subplots(figsize=(8, 4.4))
    style_axes(ax)
    ax.axhline(0, color=AXIS, lw=1)
    for v, color, ls, name in (("B0", C_B0, "-", "B0"), ("R_huber", C_THR, ":", "s3_huber"),
                               ("S5h", C_THR, "--", "s5_huber"), ("S5ft", C_THR, "-", "s5_huber_ft"),
                               ("E_huber", C_ETA, ":", "eta_huber"), ("E5_huber", C_ETA, "--", "eta_s5_huber"),
                               ("E_ft", C_ETA, "-", "eta_huber_ft")):
        m = table[table.variant == v].groupby("generation").bias30.mean().dropna()
        if len(m):
            ax.plot(m.index, m.values, color=color, ls=ls, lw=2, marker="o", ms=3.5, label=name)
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100, 200, 499])
    ax.set_xticklabels(["10", "25", "50", "100", "200", "499"])
    ax.set_xlabel("世代", color=INK2, fontsize=9)
    ax.set_ylabel("予測値 − 真値（30台、最良レイアウト）", color=INK2, fontsize=9)
    ax.set_title("GA が進むときの予測の偏り（GA のシード5本の平均）", color=INK, fontsize=11.5, loc="left")
    ax.legend(loc="best", fontsize=8, frameon=False, labelcolor=INK2, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig4_bias.png"), dpi=140)
    print(f"\nSaved: {args.out_dir}/runs.csv, summary.csv, paired_tests.csv, fig1-4")


if __name__ == "__main__":
    main()
