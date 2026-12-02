"""Figures for the eta x multi-N surrogate with the N-aware Stage 1 (2026-11-09).

  fig1_pred_vs_true.png  predicted vs true throughput on benchmark v1 (truth =
                         mean of RHCR seeds 1-5), mN2_film vs the proposal, 10/30/50 agents
  fig2_metrics.png       ranking / error metrics on v1 for the five multi-N models,
                         with one RHCR run as the noise ceiling
  fig3_ga_bias.png       predicted vs true throughput of the GA's best layout over
                         the generations (bench/data/step4)
  fig4_stage1.png        Stage 1 heatmap accuracy on the GA-region holdout, with the
                         run-to-run ceiling
  fig5_rhcr_ga.png       surrogate GA vs the GA that uses RHCR itself as the fitness
                         (final quality, quality vs wall-clock time, overfitting to
                         the RHCR seed of the fitness)
  fig6_gen_pred_vs_rhcr.png  per generation: the surrogate's prediction vs its RHCR
                         re-evaluation, the RHCR GA's own fitness, wall-clock time
  fig7_rhcr_ga50_partial.png  50 agents while the RHCR GA is still running: RHCR
                         re-evaluation of both GAs' best layouts so far

Usage: python bench/plot_s1N_report.py [--out_dir bench/data/eta/s1N_report]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_step4 import CHECKPOINTS, read_runs  # noqa: E402

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
NS = (10, 30, 50)

# v1 models: (name in eval_surrogate, label, color, line width)
MODELS = [
    ("mN2_film", "mN2_film（基準）", MUTED, 1.6),
    ("mNf_eta", "η × 台数", ORANGE, 1.6),
    ("mNf_s1N", "台数つき Stage 1", AQUA, 1.6),
    ("mNf_eta_s1N0", "η ＋ 台数なし新 Stage 1", VIOLET, 1.6),
    ("mNf_eta_s1N", "提案：η ＋ 台数つき Stage 1", BLUE, 2.6),
]
SOURCES = [("R", "ランダム（R）", MUTED), ("N", "GA の解の近傍（N）", AQUA), ("G", "GA の解（G）", BLUE)]


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def title(ax, text):
    ax.set_title(text, color=INK, fontsize=10.5, loc="left")


def v1_truth(n):
    r = pd.read_csv(os.path.join(PROJECT_ROOT, "bench/data/v1/results.csv"))
    r = r[(r.num_agents == n) & (r.target_step == 1000) & (r.status == "ok")]
    return r.groupby("layout_id").throughput.mean()


def v1_preds(name, n):
    files = glob.glob(os.path.join(PROJECT_ROOT, f"bench/data/v1/preds/{name}_*_a{n}.csv"))
    files = [f for f in files if os.path.basename(f)[len(name) + 1:].split("_")[0].isalnum()
             and len(os.path.basename(f)[len(name) + 1:].split("_")) == 2]
    path = max(files, key=os.path.getmtime)
    return pd.read_csv(path).set_index("layout_id").pred_throughput


def fig1(plt, out_dir):
    src = pd.read_csv(os.path.join(PROJECT_ROOT, "bench/data/v1/layouts.csv")).set_index("layout_id").source
    pairs = [("mN2_film", "mN2_film（基準）"), ("mNf_eta_s1N", "提案：η ＋ 台数つき Stage 1")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.2))
    for j, n in enumerate(NS):
        truth = v1_truth(n)
        lo, hi = truth.min(), truth.max()
        for i, (name, label) in enumerate(pairs):
            ax = axes[i, j]
            style(ax, grid="both")
            pred = v1_preds(name, n).reindex(truth.index)
            ok = pred.notna()
            t, p = truth[ok], pred[ok]
            lo, hi = min(lo, p.min()), max(hi, p.max())
            for s, slabel, color in SOURCES:
                m = src.reindex(t.index).values == s
                ax.scatter(t[m], p[m], s=9, color=color, alpha=0.55, lw=0, label=slabel)
            tau = stats.kendalltau(t, p).statistic
            mae = np.abs(t - p).mean()
            g = src.reindex(t.index).values == "G"
            tau_g = stats.kendalltau(t[g], p[g]).statistic
            ax.text(0.03, 0.97, f"τ = {tau:.3f}（G のみ {tau_g:.3f}）\nMAE = {mae:.3f}",
                    transform=ax.transAxes, va="top", fontsize=8.5, color=INK2)
            title(ax, f"{n}台　{label}")
        pad = 0.04 * (hi - lo)
        for i in range(2):
            ax = axes[i, j]
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=1, ls="--", zorder=0)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal")
            if i == 1:
                ax.set_xlabel("真のスループット（RHCR、シード5本の平均）", color=INK2, fontsize=9)
            if j == 0:
                ax.set_ylabel("予測スループット", color=INK2, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=3, fontsize=8.5, frameon=False, labelcolor=INK2,
               markerscale=2.2, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("予測と真値（ベンチマーク v1、1,748 レイアウト）。破線は予測 = 真値", fontsize=11.5,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(out_dir, "fig1_pred_vs_true.png"), dpi=150)
    plt.close(fig)


def fig2(plt, out_dir):
    tabs = {n: pd.read_csv(os.path.join(PROJECT_ROOT, f"bench/data/v1/eval_a{n}_s1N.csv")) for n in NS}
    metrics = [("kendall_tau", "順位の一致（Kendall τ）", "all"), ("kendall_tau", "順位の一致（G = GA の解のみ）", "G"),
               ("pair_acc_top25", "上位25%どうしのペア正答率（G）", "G"), ("mae", "平均絶対誤差 MAE（全体）", "all")]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.4))
    x = np.arange(len(NS))
    for ax, (col, label, subset) in zip(axes, metrics):
        style(ax)
        pick = lambda n, name: tabs[n][(tabs[n].predictor == name) & (tabs[n].subset == subset)][col]
        ceil = [pick(n, "RHCR_1seed") for n in NS]
        if all(len(c) for c in ceil) and col != "mae":
            ax.plot(x, [c.iloc[0] for c in ceil], color=INK2, lw=1.2, ls="--", marker="_", ms=14)
            ax.text(x[-1] + 0.08, ceil[-1].iloc[0], "RHCR 1回", fontsize=8, color=INK2, va="center")
        for name, mlabel, color, lw in MODELS:
            ys = [pick(n, name).iloc[0] for n in NS]
            ax.plot(x, ys, color=color, lw=lw, marker="o", ms=5 if lw < 2 else 7, label=mlabel,
                    markeredgecolor=SURFACE, markeredgewidth=1, zorder=3 if lw > 2 else 2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}台" for n in NS])
        ax.set_xlim(-0.3, len(NS) - 0.4)
        title(ax, label)
    axes[-1].set_yscale("log")
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5]
    axes[-1].set_yticks(ticks)
    axes[-1].set_yticklabels([str(t) for t in ticks])
    axes[-1].minorticks_off()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, frameon=False, labelcolor=INK2,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("予測精度（ベンチマーク v1、真値は RHCR シード5本の平均）。MAE 以外は高いほど良い",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "fig2_metrics.png"), dpi=150)
    plt.close(fig)


def step4_truth():
    r = pd.read_csv(os.path.join(PROJECT_ROOT, "bench/data/step4/results.csv"))
    r = r[(r.target_step == 1000) & (r.status == "ok")]
    return r.groupby(["layout_id", "num_agents"]).throughput


def trajectories(variant, n, truth_mean):
    """(generation, pred mean, true mean, time mean in hours) over the GA seeds"""
    runs = read_runs([variant])
    rows = []
    for (v, seed), df in runs.items():
        for g in CHECKPOINTS:
            key = (f"{v}_s{seed}_g{g}", n)
            row = df[df.generation == g]
            if row.empty or key not in truth_mean.index:
                continue
            rows.append({"seed": seed, "gen": g, "pred": row.pred_throughput.iloc[0],
                         "true": truth_mean[key], "hours": row.time_seconds.iloc[0] / 3600})
    return pd.DataFrame(rows, columns=["seed", "gen", "pred", "true", "hours"])


def fig3(plt, out_dir):
    tm = step4_truth().mean()
    sets = [("mNfes", "提案（η ＋ 台数つき Stage 1）", BLUE), ("mNfs", "台数つき Stage 1（スループット）", AQUA),
            ("mNf", "mN2_film（基準）", MUTED)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    short = {"mNfes": "提案", "mNfs": "台数つき Stage 1", "mNf": "基準"}
    for ax, n in zip(axes, NS):
        style(ax)
        notes = []
        for v, label, color in sets:
            d = trajectories(f"{v}_{n}", n, tm)
            if d.empty:
                continue
            m = d.groupby("gen")[["pred", "true"]].mean()
            ax.plot(m.index, m.true, color=color, lw=2.2 if v == "mNfes" else 1.6, marker="o", ms=4, label=f"{label}：真値")
            ax.plot(m.index, m.pred, color=color, lw=1.4, ls="--", label=f"{label}：予測")
            notes.append(f"{short[v]} {m.pred.iloc[-1] - m.true.iloc[-1]:+.2f}")
        ax.text(0.02, 0.98, "最終世代の予測 − 真値\n" + "\n".join(notes), transform=ax.transAxes, va="top",
                fontsize=8, color=INK2, linespacing=1.4)
        ax.set_xscale("log")
        ax.set_xticks(CHECKPOINTS)
        ax.set_xticklabels([str(g) for g in CHECKPOINTS], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlabel("世代", color=INK2, fontsize=9)
        title(ax, f"{n}台（GA の目的の台数）")
    axes[0].set_ylabel("GA の最良レイアウトのスループット", color=INK2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.2, frameon=False, labelcolor=INK2,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("GA 中の予測と真値（実線 = 真値 RHCR シード5本、破線 = サロゲートの予測、左上 = 最終世代の予測 − 真値）",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "fig3_ga_bias.png"), dpi=150)
    plt.close(fig)


def fig4(plt, out_dir):
    js = {k: json.load(open(os.path.join(PROJECT_ROOT, f"model/{k}_heatmap_predictor.json"))) for k in ("s1N", "s1N_nofilm")}
    # run-to-run correlation of the heatmaps on the GA-region holdout (CHANGELOG 2026-11-08)
    rr = {("path", 10): 0.982, ("path", 30): 0.990, ("path", 50): 0.989,
          ("stay", 10): 0.442, ("stay", 30): 0.858, ("stay", 50): 0.918}
    bars = [("filtered（元の Stage 1）", lambda kind, n: js["s1N"]["holdout_start"][f"GA@N{n}_{kind}_corr"], MUTED),
            ("新ラベル・台数なし", lambda kind, n: js["s1N_nofilm"]["holdout_final"][f"GA@N{n}_{kind}_corr"], VIOLET),
            ("新ラベル・台数あり（s1N）", lambda kind, n: js["s1N"]["holdout_final"][f"GA@N{n}_{kind}_corr"], BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, (kind, label) in zip(axes, (("path", "通過のヒートマップ"), ("stay", "滞在のヒートマップ"))):
        style(ax)
        w = 0.22
        for i, n in enumerate(NS):
            c = np.sqrt(rr[(kind, n)])
            ax.plot([i - 1.7 * w, i + 1.7 * w], [c, c], color=INK, lw=1.2, ls="--", label="上限の目安" if i == 0 else None)
        for k, (blabel, f, color) in enumerate(bars):
            xs = np.arange(len(NS)) + (k - 1) * w
            ys = [f(kind, n) for n in NS]
            ax.scatter(xs, ys, s=70 if k == 2 else 50, color=color, edgecolor=SURFACE, lw=1.2, zorder=3, label=blabel)
            for xx, yy in zip(xs, ys):
                ax.text(xx, yy - (0.006 if kind == "path" else 0.03), f"{yy:.2f}", ha="center", va="top",
                        fontsize=7.5, color=INK2)
        ax.set_xticks(np.arange(len(NS)))
        ax.set_xticklabels([f"{n}台" for n in NS])
        ax.set_xlim(-0.6, len(NS) - 0.4)
        ax.set_ylim((0.4, 1.0) if kind == "stay" else (0.9, 1.0))
        title(ax, label)
    axes[0].set_ylabel("RHCR の地図との相関（GA の領域のホールドアウト）", color=INK2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Stage 1 の精度。破線 = √（同じ条件の RHCR 2回どうしの相関）", fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(os.path.join(out_dir, "fig4_stage1.png"), dpi=150)
    plt.close(fig)


def fig5(plt, out_dir):
    g = step4_truth()
    tm = g.mean()
    r = pd.read_csv(os.path.join(PROJECT_ROOT, "bench/data/step4/results.csv"))
    r = r[(r.target_step == 1000) & (r.status == "ok")]
    other = r[r.rhcr_seed != 1].groupby(["layout_id", "num_agents"]).throughput.mean()
    rhcr = {10: "RHCR_10", 30: "RHCR", 50: "RHCR_50"}
    sets = lambda n: [(rhcr[n], "RHCR の GA", BLUE), (f"mNfes_{n}", "提案", ORANGE),
                      (f"mNfs_{n}", "台数つき Stage 1（スループット）", AQUA), ("B0", "B0（30台モデル）", MUTED)]
    tm_ok = lambda n: not trajectories(rhcr[n], n, tm).query("gen == 499").empty
    ns = [n for n in NS if tm_ok(n)]
    fig, axes = plt.subplots(len(ns), 3, figsize=(14, 4.3 * len(ns)), squeeze=False)
    summary = []
    for i, n in enumerate(ns):
        # (a) final generation per GA seed
        ax = axes[i, 0]
        style(ax)
        for k, (v, label, color) in enumerate(sets(n)):
            d = trajectories(v, n, tm)
            d = d[d.gen == 499]
            if d.empty:
                continue
            jitter = np.linspace(-0.12, 0.12, len(d))
            ax.scatter(k + jitter, d.true, s=30, color=color, edgecolor=SURFACE, lw=1, zorder=3)
            ax.plot([k - 0.25, k + 0.25], [d.true.mean()] * 2, color=INK, lw=1.6)
            ax.text(k + 0.28, d.true.mean(), f"{d.true.mean():.3f}", fontsize=8, color=INK2, va="center")
            hours = d.hours.mean()
            summary.append({"N": n, "variant": v, "label": label, "true_mean": d.true.mean(), "true_sd": d.true.std(),
                            "n_seeds": len(d), "hours": hours})
        ax.set_xticks(range(len(sets(n))))
        ax.set_xticklabels([s[1].replace("（", "\n（") for s in sets(n)], fontsize=7.8)
        ax.set_xlim(-0.5, len(sets(n)) - 0.2)
        ax.set_ylabel("最終世代の真値（RHCR シード5本）", color=INK2, fontsize=9)
        title(ax, f"{n}台：最終世代（点 = GA のシード）" + ("　RHCR の GA は1本だけ" if n == 50 else ""))
        # (b) true throughput vs wall-clock time
        ax = axes[i, 1]
        style(ax, grid="both")
        for v, label, color in sets(n):
            d = trajectories(v, n, tm)
            if d.empty:
                continue
            m = d.groupby("gen")[["true", "hours"]].mean()
            ax.plot(m.hours, m.true, color=color, lw=2 if v.startswith("mNfes") else 1.6, marker="o", ms=4, label=label)
        ax.set_xscale("log")
        ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("経過時間（時間、対数）", color=INK2, fontsize=9)
        title(ax, f"{n}台：時間あたりの解の質")
        ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="lower right")
        # (c) RHCR GA: fitness (RHCR seed 1) vs seeds 2-5
        ax = axes[i, 2]
        style(ax)
        d = trajectories(rhcr[n], n, tm)
        d["other"] = [other.get((f"{rhcr[n]}_s{s}_g{gg}", n), np.nan) for s, gg in zip(d.seed, d.gen)]
        m = d.groupby("gen")[["pred", "other"]].mean()
        ax.plot(m.index, m.pred, color=BLUE, lw=1.8, marker="o", ms=4, label="GA の評価値（RHCR シード1）")
        ax.plot(m.index, m.other, color=BLUE, lw=1.4, ls="--", marker="o", ms=4, mfc=SURFACE,
                label="同じレイアウトの RHCR シード2〜5")
        dp = trajectories(f"mNfes_{n}", n, tm)
        if not dp.empty:
            dp["other"] = [other.get((f"mNfes_{n}_s{s}_g{gg}", n), np.nan) for s, gg in zip(dp.seed, dp.gen)]
            mp = dp.groupby("gen").other.mean()
            ax.plot(mp.index, mp.values, color=ORANGE, lw=1.6, ls="--", marker="o", ms=4, mfc=SURFACE,
                    label="提案の最良の RHCR シード2〜5")
        ax.set_xscale("log")
        ax.set_xticks(CHECKPOINTS)
        ax.set_xticklabels([str(c) for c in CHECKPOINTS], fontsize=7.5)
        ax.minorticks_off()
        ax.set_xlabel("世代", color=INK2, fontsize=9)
        title(ax, f"{n}台：RHCR の GA の乱数への合わせ込み")
        ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="lower right")
    fig.suptitle("サロゲートの GA と、RHCR そのものを評価に使う GA の比較（どちらも集団100・500世代）",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "時間：サロゲートの GA は15〜30本を同時に実行したときの1本の時間（CPU を共有）。RHCR の GA も個体の評価を並列で実行（10台は1本あたり5並列）。"
             "30台の RHCR の GA は既存の実行（GA のシード0〜5）、50台はシード1だけ（25並列）、ほかはシード1〜5。", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(os.path.join(out_dir, "fig5_rhcr_ga.png"), dpi=150)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "rhcr_ga_summary.csv"), index=False)


def fig6(plt, out_dir):
    """per generation: the surrogate GA's prediction vs its RHCR re-evaluation, the RHCR GA's own fitness,
    and the wall-clock time of both GAs"""
    tm = step4_truth().mean()
    rhcr = {10: "RHCR_10", 30: "RHCR", 50: "RHCR_50"}
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), gridspec_kw={"height_ratios": [2.2, 1, 1.3]})
    end_label = lambda ax, ends, fmt, x=505: [ax.annotate(fmt(y), (x, yp), fontsize=8.5, color=INK2, va="center")
                                              for y, yp in spread(ax, ends)]
    for j, n in enumerate(NS):
        ax, axg, axt = axes[:, j]
        style(ax, grid="both")
        style(axg)
        style(axt, grid="both")
        axg.axhline(0, color=INK2, lw=1)
        ends, tends = [], []
        partial = None  # last generation of a GA that is still running
        series = [(f"mNfes_{n}", ORANGE, "提案（CNN）")] + ([(rhcr[n], BLUE, "RHCR の GA")] if n in rhcr else [])
        for v, color, label in series:
            runs = read_runs([v])
            if not runs:
                continue
            per_seed = lambda col: pd.concat([df.set_index("generation")[col].rename(s) for (_, s), df in runs.items()],
                                             axis=1).sort_index().mean(axis=1)
            seen, hours = per_seed("pred_throughput"), per_seed("time_seconds") / 3600
            is_cnn = v.startswith("mNfes")
            if seen.index[-1] < 499:
                # still running: label the line where it stops, not at the right edge
                partial = int(seen.index[-1])
                ax.annotate(f"{seen.iloc[-1]:.3f}", (partial + 6, seen.iloc[-1]), fontsize=8.5, color=INK2, va="bottom")
                axt.annotate(f"{hours.iloc[-1]:.1f} h（{partial}世代）", (partial + 6, hours.iloc[-1]), fontsize=8.5,
                             color=INK2, va="center")
            ax.plot(seen.index, seen.values, color=color, lw=1.4 if is_cnn else 2.0, ls="--" if is_cnn else "-",
                    label=f"{label}：GA が見ていた値（{'CNN の予測' if is_cnn else 'RHCR 1回'}）")
            axt.plot(hours.index, hours.values, color=color, lw=2, label=label)
            if seen.index[-1] >= 499:
                ends.append(seen.iloc[-1])
                tends.append(hours.iloc[-1])
            if is_cnn:
                d = trajectories(v, n, tm)
                m = d.groupby("gen").true.agg(["mean", "min", "max"])
                ax.fill_between(m.index, m["min"], m["max"], color=color, alpha=0.12, lw=0)
                ax.plot(m.index, m["mean"], color=color, lw=2.2, marker="o", ms=5, markeredgecolor=SURFACE,
                        label=f"{label}：RHCR で評価し直した値（シード1〜5）")
                ends.append(m["mean"].iloc[-1])
                gap = d.assign(gap=d.pred - d.true)
                axg.scatter(gap.gen, gap.gap, s=12, color=color, alpha=0.45, lw=0)
                gm = gap.groupby("gen").gap.mean()
                axg.plot(gm.index, gm.values, color=color, lw=1.8, marker="o", ms=4, markeredgecolor=SURFACE)
        end_label(ax, ends, lambda y: f"{y:.3f}")
        axt.set_ylim(bottom=0)
        end_label(axt, tends, lambda y: f"{y:.2f} h")
        for a in (ax, axg, axt):
            a.set_xlim(-10, 555)
            a.set_xticks([0, 100, 200, 300, 400, 500])
        title(ax, f"{n}台" + ("（RHCR の GA はなし）" if n not in rhcr else
                               f"（RHCR の GA は途中：{partial}世代、シード1のみ）" if partial else
                               "（RHCR の GA はシード1のみ）" if n == 50 else ""))
        title(axt, f"{n}台：経過時間")
        axt.set_xlabel("世代", color=INK2, fontsize=9)
        if j == 0:
            ax.set_ylabel("最良レイアウトのスループット", color=INK2, fontsize=9)
            axg.set_ylabel("提案：予測 − 評価し直し", color=INK2, fontsize=9)
            axt.set_ylabel("経過時間（時間）", color=INK2, fontsize=9)
    lo = min(a.get_ylim()[0] for a in axes[1])
    hi = max(a.get_ylim()[1] for a in axes[1])
    for a in axes[1]:
        a.set_ylim(lo, hi)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, frameon=False, labelcolor=INK2, bbox_to_anchor=(0.5, -0.003))
    fig.suptitle("世代ごとのスループットと計算時間（GA のシード5本の平均。帯 = 評価し直した値のシード間の最小〜最大）",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.945, "中段：提案の予測 − RHCR で評価し直した値（点 = GA のシード、線 = 平均）。"
             "下段の時間：提案は15〜30本を同時に実行して CPU を共有、RHCR の GA は1本あたり RHCR を並列実行（10台は5並列）。",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    fig.savefig(os.path.join(out_dir, "fig6_gen_pred_vs_rhcr.png"), dpi=150)
    plt.close(fig)


def fig7(plt, out_dir):
    """50 agents, RHCR GA still running: RHCR re-evaluation (seeds 1-5) of both GAs' best layouts at the
    checkpoints reached so far, against the generation and against the wall-clock time"""
    n, v_rhcr, v_cnn = 50, "RHCR_50", "mNfes_50"
    tm = step4_truth().mean()
    runs = read_runs([v_rhcr])
    if not runs:
        return
    log = next(iter(runs.values()))
    last = int(log.generation.iloc[-1])
    dr, dc = trajectories(v_rhcr, n, tm), trajectories(v_cnn, n, tm)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    style(ax, grid="both")
    ax.plot(log.generation, log.pred_throughput, color=BLUE, lw=1.4, alpha=0.55,
            label="RHCR の GA：GA が見ていた値（RHCR 1回）")
    ax.plot(dr.gen, dr.true, color=BLUE, lw=2.2, marker="o", ms=6, markeredgecolor=SURFACE,
            label="RHCR の GA：RHCR で評価し直した値（シード1〜5）")
    mc = dc.groupby("gen").true.agg(["mean", "min", "max"])
    ax.fill_between(mc.index, mc["min"], mc["max"], color=ORANGE, alpha=0.12, lw=0)
    ax.plot(mc.index, mc["mean"], color=ORANGE, lw=2.2, marker="o", ms=6, markeredgecolor=SURFACE,
            label="提案：RHCR で評価し直した値（GA のシード5本の平均）")
    for x, y, c in ((dr.gen.iloc[-1], dr.true.iloc[-1], BLUE), (mc.index[-1], mc["mean"].iloc[-1], ORANGE)):
        ax.annotate(f"{y:.3f}", (x + 8, y), fontsize=8.5, color=INK2, va="center")
    if last < 499:
        ax.axvline(last, color=AXIS, lw=1, ls=":")
        ax.text(last + 4, ax.get_ylim()[1], f"いま {last}世代", fontsize=8, color=INK2, va="top")
    ax.set_xlim(-10, 560)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_xlabel("世代", color=INK2, fontsize=9)
    ax.set_ylabel("最良レイアウトのスループット（50台）", color=INK2, fontsize=9)
    title(ax, "世代ごとの最良レイアウト")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="lower right")
    ax = axes[1]
    style(ax, grid="both")
    ax.plot(dr.hours, dr.true, color=BLUE, lw=2.2, marker="o", ms=6, markeredgecolor=SURFACE, label="RHCR の GA（GA のシード1）")
    mh = dc.groupby("gen")[["hours", "true"]].mean()
    ax.plot(mh.hours, mh.true, color=ORANGE, lw=2.2, marker="o", ms=6, markeredgecolor=SURFACE, label="提案（GA のシード5本の平均）")
    for (x, y) in ((dr.hours.iloc[-1], dr.true.iloc[-1]), (mh.hours.iloc[-1], mh.true.iloc[-1])):
        ax.annotate(f"{y:.3f}\n{x:.1f} h" if x >= 2 else f"{y:.3f}\n{x:.2f} h", (x * 1.12, y), fontsize=8.5,
                    color=INK2, va="center")
    ax.set_xscale("log")
    ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(0.006, 80)
    ax.minorticks_off()
    ax.set_xlabel("経過時間（時間、対数）", color=INK2, fontsize=9)
    title(ax, "時間あたりの解の質（RHCR で評価し直した値）")
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="lower right")
    fig.suptitle(("50台：RHCR の GA と提案（" if last >= 499 else f"50台の途中経過：RHCR の GA は {last}世代まで（")
                 + f"RHCR の GA は {log.time_seconds.iloc[-1] / 3600:.1f} 時間、GA のシード1、25並列）",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(out_dir, "fig7_rhcr_ga50_partial.png"), dpi=150)
    plt.close(fig)


def spread(ax, ys, frac=0.045):
    """end-of-line label positions pushed apart so they do not overlap: [(value, y position)]"""
    lo, hi = ax.get_ylim()
    placed = []
    for y in sorted(ys):
        placed.append(max(y, placed[-1] + frac * (hi - lo)) if placed else y)
    return list(zip(sorted(ys), placed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/eta/s1N_report"))
    parser.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["figure.facecolor"] = SURFACE
    for k in args.figs:
        {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7}[k](plt, args.out_dir)
        print(f"fig{k} done")


if __name__ == "__main__":
    main()
