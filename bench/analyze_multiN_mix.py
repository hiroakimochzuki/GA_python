"""Option 2 (multi-N objective GA) vs the GAs for one number of agents: true
(RHCR) throughput of the final best layouts at every N, the surrogate's
prediction against RHCR, and convergence.

Inputs
  bench/data/step4         checkpoint layouts of every GA, RHCR at 10/30/50 agents
  bench/data/final_multiN  final (gen 499) layouts of the N-related GAs, RHCR at 20/40
Outputs (in --out_dir, default bench/data/final_multiN)
  final_truth.csv          variant, seed, N, true throughput (mean over RHCR seeds 1-5), prediction
  final_summary.csv        per variant and N: mean/std of truth and of truth / B0
  fig1_ratio_to_B0.png     true throughput at N = 10..50 relative to B0
  fig2_pred_vs_rhcr.png    mN2_film prediction vs RHCR, one panel per N
  fig3_convergence.png     true throughput at 10/30/50 vs generation
  fig4_objective.png       multi-N objective (mean over 10/30/50 of value / ref) by
                           prediction vs by RHCR, per variant
  fig5_time.png            true throughput at 10/30/50 vs wall-clock time of the GA,
                           surrogate GAs vs the GA with RHCR as the fitness (variant RHCR)
  fig6_rhcr_overfit.png    30 agents: the value each GA optimises vs RHCR seed 1 (the
                           RHCR GA's own seed) and seeds 2-5, per generation

Example:
  python bench/analyze_multiN_mix.py
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

AGENTS = [10, 20, 30, 40, 50]
# variant -> (label, color). Colors: validated categorical slots 1-6 in this
# order (adjacent CVD dE >= 9.1); B0 is the neutral reference.
STYLE = {
    "mix_mean": ("複数台数GA（平均）", "#2a78d6"),
    "mix_min": ("複数台数GA（最悪値）", "#eb6834"),
    "mNf_10": ("10台で最適化", "#1baf7a"),
    "mNf_30": ("30台で最適化", "#eda100"),
    "mNf_50": ("50台で最適化", "#e87ba4"),
    "S5ft": ("30台で最適化（Step 5 モデル）", "#6250d6"),
    "B0": ("B0（元のモデル、30台で最適化）", "#898781"),
    "RHCR": ("RHCR のみの GA（30台で最適化）", "#0b0b0b"),
}
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"
TARGET = {"mNf_10": 10, "mNf_30": 30, "mNf_50": 50, "mN2_10": 10, "mN2_30": 30, "mN2_50": 50,
          "mN10": 10, "mN30": 30, "mN50": 50, "B0": 30, "S5ft": 30, "RHCR": 30}


def load_truth():
    frames = []
    for d in ("bench/data/step4", "bench/data/final_multiN"):
        r = pd.read_csv(os.path.join(PROJECT_ROOT, d, "results.csv"), dtype={"layout_id": str})
        frames.append(r[(r.target_step == 1000)])
    res = pd.concat(frames)
    res.loc[res.status != "ok", "throughput"] = 0.0
    truth = res.groupby(["layout_id", "num_agents"]).throughput.mean().rename("truth").reset_index()
    parts = truth.layout_id.str.extract(r"^(?P<variant>.+)_s(?P<seed>\d+)_g(?P<generation>\d+)$")
    truth = pd.concat([truth, parts], axis=1).dropna(subset=["variant"])
    truth["seed"] = truth.seed.astype(int)
    truth["generation"] = truth.generation.astype(int)
    return truth.rename(columns={"num_agents": "N"})


def predictions(layout_ids, out_dir, model):
    """mN2_film prediction at every N for the final layouts (cached)."""
    cache = os.path.join(out_dir, "final_pred.csv")
    if os.path.exists(cache):
        p = pd.read_csv(cache)
        if set(layout_ids) <= set(p.layout_id):
            return p
    import src.facility as facility
    from bench.build_benchmark import build_layout_info, str_to_genes
    from src.surrogate import SurrogateEvaluator
    layouts = pd.read_csv(os.path.join(out_dir, "layouts.csv"), dtype=str).set_index("layout_id")
    fac = facility.load_facilities_from_file(os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    infos = [build_layout_info(fac, flow, str_to_genes(layouts.at[lid, "genes"])) for lid in layout_ids]
    rows = []
    for n in AGENTS:
        ev = SurrogateEvaluator(os.path.join(PROJECT_ROOT, "model/filtered_heatmap_predictor.keras"),
                                os.path.join(PROJECT_ROOT, model), target_step=1000, num_agents=n)
        for lid, r in zip(layout_ids, ev.evaluate_batch(infos)):
            rows.append({"layout_id": lid, "N": n, "pred": r["completed_tasks"] / 1000})
    p = pd.DataFrame(rows)
    p.to_csv(cache, index=False)
    return p


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/final_multiN"))
    parser.add_argument("--model", default="model/mN2_film_throughput_predictor.keras")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["figure.facecolor"] = SURFACE

    truth = load_truth()
    final = truth[(truth.generation == 499) & truth.variant.isin(STYLE)].copy()
    final = final[final.N.isin(AGENTS)]
    pred = predictions(sorted(final.layout_id.unique()), args.out_dir, args.model)
    final = final.merge(pred, on=["layout_id", "N"], how="left")
    b0 = final[final.variant == "B0"].groupby("N").truth.mean()
    final["ratio_b0"] = final.truth / final.N.map(b0)
    final.sort_values(["variant", "seed", "N"]).to_csv(os.path.join(args.out_dir, "final_truth.csv"), index=False)

    summary = final.groupby(["variant", "N"]).agg(truth_mean=("truth", "mean"), truth_std=("truth", "std"),
                                                  ratio_b0_mean=("ratio_b0", "mean"), ratio_b0_std=("ratio_b0", "std"),
                                                  pred_mean=("pred", "mean"), n=("seed", "count")).reset_index()
    summary.to_csv(os.path.join(args.out_dir, "final_summary.csv"), index=False)
    table = summary.pivot(index="variant", columns="N", values="truth_mean").loc[list(STYLE)]
    table["平均（B0比）"] = summary.pivot(index="variant", columns="N", values="ratio_b0_mean").loc[list(STYLE)].mean(axis=1)
    table["最悪（B0比）"] = summary.pivot(index="variant", columns="N", values="ratio_b0_mean").loc[list(STYLE)].min(axis=1)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("True throughput of the final best layout (mean over GA seeds 1-5 of the mean over RHCR seeds 1-5)")
        print(table.to_string())

    print("\nPaired comparison over GA seeds (same seed), true throughput:")
    piv = final.pivot_table(index=["N", "seed"], columns="variant", values="truth")
    for n in AGENTS:
        p = piv.loc[n]
        for a in ("mix_mean", "mix_min"):
            for b in ("B0", f"mNf_{n}" if f"mNf_{n}" in p else None):
                if b is None:
                    continue
                d = (p[a] - p[b]).dropna()
                pv = stats.ttest_rel(p[a][d.index], p[b][d.index]).pvalue
                print(f"  N={n}: {a} - {b} = {d.mean():+.3f} ({(d > 0).sum()}/{len(d)} wins, p={pv:.3f})")

    # The RHCR GA has GA seeds 0-5, so compare it unpaired (Welch)
    print("\nRHCR-only GA vs the others (Welch t-test over GA seeds), true throughput:")
    for n in AGENTS:
        r = final[(final.N == n) & (final.variant == "RHCR")].truth
        for b in ("B0", "S5ft", f"mNf_{n}", "mix_mean", "mix_min"):
            o = final[(final.N == n) & (final.variant == b)].truth
            if len(o) < 2:
                continue
            pv = stats.ttest_ind(r, o, equal_var=False).pvalue
            print(f"  N={n}: RHCR ({r.mean():.3f}, n={len(r)}) - {b} ({o.mean():.3f}) = {r.mean() - o.mean():+.3f}, p={pv:.3f}")

    # Fig 1: truth / B0 at each N
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    style_axes(ax)
    ax.axhline(1.0, color=STYLE["B0"][1], linewidth=1.5, linestyle="--", zorder=1)
    ax.text(AGENTS[-1] + 2.8, 1.003, "B0 = 1", color=INK2, fontsize=9, ha="right", va="bottom")
    offsets = np.linspace(-1.2, 1.2, len(STYLE) - 1)
    for off, v in zip(offsets, [v for v in STYLE if v != "B0"]):
        s = summary[summary.variant == v].set_index("N").loc[AGENTS]
        label, color = STYLE[v]
        x = np.array(AGENTS) + off
        ax.errorbar(x, s.ratio_b0_mean, yerr=s.ratio_b0_std, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=0, elinewidth=1.2, label=label, zorder=3)
    ax.set_xticks(AGENTS)
    ax.set_xticklabels([f"{n}台" for n in AGENTS])
    ax.set_xlim(AGENTS[0] - 4, AGENTS[-1] + 3)
    ax.set_xlabel("RHCR で評価した台数（20台・40台はどの GA も目的にしていない）")
    ax.set_ylabel("真のスループット（B0 との比）")
    ax.set_title("GA の最終世代の最良レイアウトを、各台数で RHCR 評価した結果", color=INK, fontsize=12, loc="left")
    ax.legend(loc="lower left", fontsize=8.5, frameon=False, ncol=2, labelcolor=INK2)
    fig.text(0.01, 0.01, "点：GA のシード5本の平均（各レイアウトは RHCR シード5本の平均）、縦線：シード間の標準偏差。"
             "単一台数の GA と複数台数の GA は mN2_film モデル。", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(args.out_dir, "fig1_ratio_to_B0.png"), dpi=150)
    plt.close(fig)

    # Fig 2: prediction vs RHCR per N
    fig, axes = plt.subplots(1, len(AGENTS), figsize=(15, 3.7))
    groups = [("単一台数の GA", lambda v: v.startswith("mNf_"), STYLE["B0"][1]),
              (STYLE["mix_mean"][0], lambda v: v == "mix_mean", STYLE["mix_mean"][1]),
              (STYLE["mix_min"][0], lambda v: v == "mix_min", STYLE["mix_min"][1])]
    for ax, n in zip(axes, AGENTS):
        style_axes(ax)
        d = final[(final.N == n) & (final.variant.str.startswith("mNf_") | final.variant.str.startswith("mix_"))]
        lo, hi = min(d.truth.min(), d.pred.min()), max(d.truth.max(), d.pred.max())
        pad = (hi - lo) * 0.08
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=AXIS, linewidth=1, zorder=1)
        for label, sel, color in groups:
            g = d[d.variant.map(sel)]
            if label == "単一台数の GA":
                own = g.variant.map(TARGET) == n
                ax.scatter(g.pred[own], g.truth[own], s=46, color=color, edgecolor=SURFACE, linewidth=1.5,
                           label="単一台数の GA（この台数が目的）", zorder=3)
                ax.scatter(g.pred[~own], g.truth[~own], s=46, facecolor="none", edgecolor=color, linewidth=1.3,
                           label="単一台数の GA（他の台数が目的）", zorder=3)
            else:
                ax.scatter(g.pred, g.truth, s=46, color=color, edgecolor=SURFACE, linewidth=1.5, label=label, zorder=4)
        tau = stats.kendalltau(d.pred, d.truth)[0]
        mae = (d.pred - d.truth).abs().mean()
        ax.set_title(f"{n}台　τ={tau:.2f}　MAE={mae:.3f}", color=INK, fontsize=10, loc="left")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("予測（mN2_film）")
        if n == AGENTS[0]:
            ax.set_ylabel("RHCR（シード5本の平均）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False, labelcolor=INK2)
    fig.suptitle("サロゲートの予測と RHCR の真値（最終世代の最良レイアウト、灰色の線は y = x）", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(os.path.join(args.out_dir, "fig2_pred_vs_rhcr.png"), dpi=150)
    plt.close(fig)

    # Fig 3: convergence at 10/30/50
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ck = truth[truth.variant.isin(STYLE)]
    for ax, n in zip(axes, (10, 30, 50)):
        style_axes(ax)
        ends = []
        for v in ("RHCR", "B0", f"mNf_{n}", "mix_mean", "mix_min"):
            c = ck[(ck.variant == v) & (ck.N == n)].groupby("generation").truth
            label, color = STYLE[v]
            ax.plot(c.mean().index, c.mean().values, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, linestyle="--" if v == "B0" else "-", label=label)
            ends.append((c.mean().iloc[-1], c.mean().index[-1]))
        # end values, pushed apart so they do not overlap
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.045
        ys = []
        for y, _ in sorted(ends):
            ys.append(max(y, ys[-1] + gap) if ys else y)
        for (y, x), ty in zip(sorted(ends), ys):
            ax.annotate(f"{y:.3f}", (x, y), xytext=(x * 1.12, ty), fontsize=8, color=INK2, va="center")
        ax.set_xscale("log")
        ax.set_xlim(8, 1000)
        ax.set_xlabel("世代")
        ax.set_title(f"{n}台での真のスループット", color=INK, fontsize=11, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right", labelcolor=INK2)
    axes[0].set_ylabel("最良レイアウトの真値（GA シード5本の平均）")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig3_convergence.png"), dpi=150)
    plt.close(fig)
    # Fig 4: the multi-N objective scored by the surrogate and by RHCR. ref_N
    # for the prediction = the GA's --objective_refs; for RHCR = the best true
    # value of the single-N GAs (mNf_N) at N.
    refs_pred = {10: 0.934, 30: 2.541, 50: 3.704}
    refs_true = summary[summary.variant.isin(["mNf_10", "mNf_30", "mNf_50"])].groupby("N").truth_mean.max()
    d = final[final.N.isin(refs_pred)].copy()
    d["sp"] = d.pred / d.N.map(refs_pred)
    d["st"] = d.truth / d.N.map(refs_true)
    obj = d.groupby(["variant", "seed"])[["sp", "st"]].mean().groupby("variant").agg(["mean", "std"])
    obj.columns = [f"{a}_{b}" for a, b in obj.columns]
    obj.to_csv(os.path.join(args.out_dir, "objective_scores.csv"))
    print("\nMulti-N objective (mean over 10/30/50 of value / ref): prediction vs RHCR")
    print(obj.round(3).to_string())
    # Slope chart: each variant's score by prediction (left) and by RHCR (right).
    # mNf_10 (0.88 on both sides) is left out so the close ones stay readable.
    show = [v for v in STYLE if v != "mNf_10"]
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    style_axes(ax)
    ax.grid(False, axis="x")

    def spread(vals, gap):
        order = np.argsort(vals)
        out = np.array(vals, dtype=float)
        for i in range(1, len(order)):
            out[order[i]] = max(out[order[i]], out[order[i - 1]] + gap)
        return out

    left = [obj.at[v, "sp_mean"] for v in show]
    right = [obj.at[v, "st_mean"] for v in show]
    for v, yl, yr in zip(show, left, right):
        label, color = STYLE[v]
        ax.plot([0, 1], [yl, yr], color=color, linewidth=2.2, linestyle="--" if v == "B0" else "-",
                marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    for v, y, ty in zip(show, left, spread(left, 0.0018)):
        ax.annotate(f"{STYLE[v][0]}  {y:.3f}", (0, y), xytext=(-0.06, ty), fontsize=8.5, color=INK2,
                    ha="right", va="center")
    for v, y, ty in zip(show, right, spread(right, 0.0018)):
        ax.annotate(f"{y:.3f}  {STYLE[v][0]}", (1, y), xytext=(1.06, ty), fontsize=8.5, color=INK2,
                    ha="left", va="center")
    ax.set_xlim(-1.25, 2.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["予測（mN2_film）", "RHCR（真値）"], fontsize=10, color=INK)
    ax.set_ylabel("目的関数値：10/30/50台での「参照値との比」の平均")
    ax.set_title("複数台数の目的関数：予測では複数台数GAが最良、真値では B0 が最良", color=INK, fontsize=11, loc="left")
    fig.text(0.01, 0.01, "参照値：予測は GA に与えた値（単一台数 GA の最終予測）、RHCR は単一台数 GA の最良の真値。"
             "GA シード5本の平均。10台で最適化（0.88）は省略。", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(args.out_dir, "fig4_objective.png"), dpi=150)
    plt.close(fig)

    # Fig 5: true throughput vs wall-clock time of the GA
    from bench.analyze_step4 import read_runs
    times = pd.concat([df[["generation", "time_seconds"]].assign(variant=v, seed=sd)
                       for (v, sd), df in read_runs(["RHCR", "B0", "S5ft", "mNf_10", "mNf_30", "mNf_50",
                                                    "mix_mean", "mix_min"]).items()])
    ct = truth.merge(times, on=["variant", "seed", "generation"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, n in zip(axes, (10, 30, 50)):
        style_axes(ax)
        for v in ("RHCR", "B0", f"mNf_{n}", "mix_mean"):
            c = ct[(ct.variant == v) & (ct.N == n)].groupby("generation")[["time_seconds", "truth"]].mean()
            label, color = STYLE[v]
            ax.plot(c.time_seconds / 3600, c.truth, color=color, linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, linestyle="--" if v == "B0" else "-", label=label)
        ax.set_xscale("log")
        ax.set_xlabel("GA の経過時間（時間、対数）")
        ax.set_title(f"{n}台での真のスループット", color=INK, fontsize=11, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="lower right", labelcolor=INK2)
    axes[0].set_ylabel("最良レイアウトの真値（GA シードの平均）")
    fig.text(0.01, 0.01, "点：世代 10, 25, 50, 100, 200, 300, 400, 499 の最良レイアウト（RHCR シード5本で評価）。"
             "RHCR のみの GA は1個体を RHCR 1回（PBS、30台、1000ステップ）で評価、GA シード0〜5。"
             "サロゲートの GA は CPU で15本並行に実行したときの時間。", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(args.out_dir, "fig5_time.png"), dpi=150)
    plt.close(fig)
    print("\nWall-clock time per GA run (hours, mean over seeds) at generation 499:")
    print((ct[(ct.generation == 499) & (ct.N == 30)].groupby("variant").time_seconds.mean() / 3600).round(2).to_string())

    # Fig 6: what the GA sees vs RHCR on the GA's own seed and on other seeds
    res = pd.concat([pd.read_csv(os.path.join(PROJECT_ROOT, d, "results.csv"), dtype={"layout_id": str})
                     for d in ("bench/data/step4",)])
    res = res[(res.num_agents == 30) & (res.target_step == 1000) & (res.status == "ok")]
    by_seed = res.assign(own=res.rhcr_seed == 1).groupby(["layout_id", "own"]).throughput.mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rows = []
    for ax, v, seen in zip(axes, ("RHCR", "B0"), ("GA の評価値（RHCR 1回 = シード1）", "GA の評価値（サロゲートの予測）")):
        style_axes(ax)
        runs = read_runs([v])
        g = []
        for (_, sd), df in runs.items():
            for gen in sorted(set(ct.generation)):
                lid = f"{v}_s{sd}_g{gen}"
                if lid not in by_seed.index or df[df.generation == gen].empty:
                    continue
                g.append({"generation": gen, "seen": -df[df.generation == gen].best_fitness.iloc[0],
                          "own": by_seed.at[lid, True], "other": by_seed.at[lid, False]})
        g = pd.DataFrame(g).groupby("generation").mean()
        rows.append(g.assign(variant=v))
        for col, label, color, ls in (("seen", seen, "#2a78d6", "-"),
                                      ("own", "RHCR シード1", "#eb6834", "-"),
                                      ("other", "RHCR シード2〜5 の平均", "#0b0b0b", "-")):
            ax.plot(g.index, g[col], color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                    linestyle=ls, label=label)
        # end values (identical ones once), pushed apart so they do not overlap
        ends = sorted({round(g[c].iloc[-1], 3) for c in ("seen", "own", "other")})
        ys = []
        for y in ends:
            ys.append(max(y, ys[-1] + 0.012) if ys else y)
        for y, ty in zip(ends, ys):
            ax.annotate(f"{y:.3f}", (g.index[-1], y), xytext=(g.index[-1] * 1.12, ty), fontsize=8, color=INK2,
                        va="center")
        ax.set_xscale("log")
        ax.set_xlim(8, 1200)
        ax.set_xlabel("世代")
        ax.set_title(STYLE[v][0], color=INK, fontsize=11, loc="left")
        ax.legend(fontsize=8.5, frameon=False, loc="lower right", labelcolor=INK2)
    axes[0].set_ylabel("最良レイアウトの30台スループット")
    fig.suptitle("RHCR のみの GA は、評価に使った乱数（シード1）に合わせ込む", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig6_rhcr_overfit.png"), dpi=150)
    plt.close(fig)
    with pd.option_context("display.float_format", "{:.3f}".format):
        print("\n30 agents: value the GA optimises vs RHCR seed 1 vs seeds 2-5 (mean over GA seeds)")
        print(pd.concat(rows).reset_index().set_index(["variant", "generation"]).to_string())

    print(f"\nSaved: {args.out_dir}/final_truth.csv, final_summary.csv, fig1_ratio_to_B0.png, "
          f"fig2_pred_vs_rhcr.png, fig3_convergence.png, fig4_objective.png, fig5_time.png, fig6_rhcr_overfit.png")


if __name__ == "__main__":
    main()
