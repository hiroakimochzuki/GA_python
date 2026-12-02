"""GA with Stage 2 trained with a ranking loss (bench/run_step3_ga.sh): figures.

Reads <step4_dir>/step4_runs.csv written by
  python bench/analyze_step4.py report --out_dir <step4_dir> \
      --variants B0 S5h S5ft R_huber R_toprank R_listnet R5_listnet
and writes, into --out_dir,
  fig1_final.png        true throughput of the final best (generation 499) at
                        10/30/50 agents, one dot per GA seed
  fig2_convergence.png  true throughput (30 agents) of the best so far vs generation
  paired_tests.csv      paired t-tests over GA seeds (same seed = same initial population)
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STYLE = {
    "B0": ("B0（filtered、Huber）", "#898781"),
    "R_huber": ("s3_huber（Huber、基準）", "#2a78d6"),
    "R_toprank": ("s3_toprank_rand（順位）", "#eb6834"),
    "R_listnet": ("s3_listnet（順位）", "#1baf7a"),
    "R5_listnet": ("s5_listnet（順位＋GAデータ）", "#eda100"),
    "S5ft": ("s5_huber_ft（Huber＋GAデータ）", "#6250d6"),
}
PAIRS = [("R_toprank", "R_huber"), ("R_listnet", "R_huber"), ("R_huber", "B0"),
         ("R5_listnet", "S5h"), ("R5_listnet", "S5ft")]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs_csv", default=os.path.join(PROJECT_ROOT, "bench/data/step4/rankga/step4_runs.csv"))
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/step4/rankga"))
    args = parser.parse_args()
    t = pd.read_csv(args.runs_csv)

    rows = []
    for gen in sorted(t.generation.unique()):
        d = t[t.generation == gen].pivot(index="seed", columns="variant")
        for n in (10, 30, 50):
            for a, b in PAIRS:
                x, y = d[f"true{n}"][a], d[f"true{n}"][b]
                rows.append({"generation": gen, "agents": n, "variant": a, "baseline": b,
                             "diff": (x - y).mean(), "wins": int((x > y).sum()),
                             "p": stats.ttest_rel(x, y).pvalue})
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "paired_tests.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["figure.facecolor"] = SURFACE

    final = t[t.generation == 499]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    order = list(STYLE)
    rng = np.random.default_rng(0)
    for ax, n in zip(axes, (10, 30, 50)):
        style_axes(ax)
        for i, v in enumerate(order):
            y = final[final.variant == v][f"true{n}"].values
            color = STYLE[v][1]
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=22, color=color, alpha=0.55,
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
            ax.hlines(y.mean(), i - 0.25, i + 0.25, color=color, lw=2.5, zorder=4)
            ax.text(i + 0.28, y.mean(), f"{y.mean():.3f}", fontsize=7, color=INK2, va="center", ha="left",
                    zorder=5)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([v.replace("_", "\n", 1) for v in order], fontsize=7.5, color=INK2)
        ax.set_title(f"{n}台", color=INK, fontsize=10.5, loc="left")
    axes[0].set_ylabel("真のスループット（RHCR、シード5本の平均）", color=INK2, fontsize=9)
    handles = [plt.Line2D([], [], color=c, lw=2.5) for _, c in STYLE.values()]
    fig.legend(handles, [l for l, _ in STYLE.values()], loc="lower center", ncol=3, fontsize=8.5,
               frameon=False, labelcolor=INK2)
    fig.suptitle("順位を学習したモデルで 30台の GA を実行：最終世代の最良レイアウト（点＝GA のシード、線＝平均）",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(os.path.join(args.out_dir, "fig1_final.png"), dpi=140)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    style_axes(ax)
    ends = []
    for v, (label, color) in STYLE.items():
        m = t[t.variant == v].groupby("generation").true30.mean()
        ax.plot(m.index, m.values, color=color, lw=2, marker="o", ms=4, label=label)
        ends.append((m.values[-1], v))
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100, 200, 499])
    ax.set_xticklabels(["10", "25", "50", "100", "200", "499"])
    ax.set_xlabel("世代", color=INK2, fontsize=9)
    ax.set_ylabel("その世代の最良レイアウトの真値（30台）", color=INK2, fontsize=9)
    ax.set_title("真のスループットの推移（GA のシード5本の平均）", color=INK, fontsize=11.5, loc="left")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig2_convergence.png"), dpi=140)
    print(f"Saved: {args.out_dir}/fig1_final.png, fig2_convergence.png, paired_tests.csv")


if __name__ == "__main__":
    main()
