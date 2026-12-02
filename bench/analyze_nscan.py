"""How well do the N-aware surrogates predict at fleet sizes they were not trained on?

The models were trained at N = 10, 30, 50. bench/data/nscan holds 300 layouts of
benchmark v1 (100 each of R / N / G) evaluated with RHCR at N = 20, 40 (inside the
trained range) and 60 (outside), seeds 1-5; their 10/30/50-agent truth comes from
bench/data/v1. The surrogates are also asked at 70 and 80 agents (no truth) to show
where the prediction goes.

  nscan_metrics.csv  per model and N: Kendall tau (all, G only), MAE, mean bias,
                     plus the RHCR_1seed noise ceiling
  nscan.png          tau, mean level and scatter at the largest N with truth

Usage:
  python bench/build_benchmark.py evaluate --out_dir bench/data/nscan --agents 20 40 60
  python bench/analyze_nscan.py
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

from build_benchmark import build_layout_info, str_to_genes  # noqa: E402
from eval_surrogate import predict  # noqa: E402

import src.facility as facility  # noqa: E402

TRAINED = (10, 30, 50)
MODELS = [  # (name, Stage 1, Stage 2, label, color)
    ("mN2_film", "model/filtered_heatmap_predictor.keras", "model/mN2_film_throughput_predictor.keras",
     "mN2_film（基準）", "#898781"),
    ("mNf_s1N", "model/s1N_heatmap_predictor.keras", "model/mNf_s1N_throughput_predictor.keras",
     "台数つき Stage 1（スループット目標）", "#1baf7a"),
    ("mNf_eta_s1N", "model/s1N_heatmap_predictor.keras", "model/mNf_eta_s1N_throughput_predictor.keras",
     "提案（η ＋ 台数つき Stage 1）", "#eb6834"),
    # Same with eta = 1.05 * sigmoid(L(N) + S(N) z) (train_stage2_multiN.py --eta_link sigmoid, 2026-11-12)
    ("mNf_etaS_s1N", "model/s1N_heatmap_predictor.keras", "model/mNf_etaS_s1N_throughput_predictor.keras",
     "提案＋シグモイド出力", "#7a4fc9"),
    # Same two, labels = mean over RHCR seeds 1-3 / 1-5 (train_stage2_multiN.py --rhcr_seeds, 2026-11-19)
    ("mNf_eta_s1N_ms3", "model/s1N_heatmap_predictor.keras", "model/mNf_eta_s1N_ms3_throughput_predictor.keras",
     "提案・3シード平均ラベル", "#c98500"),
    ("mNf_etaS_s1N_ms3", "model/s1N_heatmap_predictor.keras", "model/mNf_etaS_s1N_ms3_throughput_predictor.keras",
     "シグモイド・3シード平均ラベル", "#e87ba4"),
    ("mNf_eta_s1N_ms5", "model/s1N_heatmap_predictor.keras", "model/mNf_eta_s1N_ms5_throughput_predictor.keras",
     "提案・5シード平均ラベル", "#2a78d6"),
    ("mNf_etaS_s1N_ms5", "model/s1N_heatmap_predictor.keras", "model/mNf_etaS_s1N_ms5_throughput_predictor.keras",
     "シグモイド・5シード平均ラベル", "#008300"),
]


def truth_table(n, bench_dirs):
    """(layout x seed) mean throughput at n agents; a failed run is NaN"""
    frames = []
    for d in bench_dirs:
        r = pd.read_csv(os.path.join(PROJECT_ROOT, d, "results.csv"), dtype={"layout_id": str})
        frames.append(r[(r.num_agents == n) & (r.target_step == 1000) & (r.solver == "PBS")])
    r = pd.concat(frames)
    if r.empty:
        return None
    r.loc[r.status != "ok", "throughput"] = np.nan
    return r.pivot_table(index="layout_id", columns="rhcr_seed", values="throughput", aggfunc="mean", dropna=False)


def one_seed_tau(per_seed):
    """mean over seeds of tau(one seed, mean of the other seeds)"""
    taus = []
    for s in per_seed.columns:
        rest = per_seed.drop(columns=s).mean(axis=1)
        taus.append(stats.kendalltau(per_seed[s], rest).statistic)
    return float(np.mean(taus))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench_dir", default="bench/data/nscan")
    parser.add_argument("--truth_dirs", nargs="+", default=["bench/data/v1", "bench/data/nscan"])
    parser.add_argument("--agents", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60])
    parser.add_argument("--extra_agents", type=int, nargs="+", default=[70, 80], help="Predicted only")
    args = parser.parse_args()
    bench = os.path.join(PROJECT_ROOT, args.bench_dir)

    layouts = pd.read_csv(os.path.join(bench, "layouts.csv"), dtype=str)
    with open(os.path.join(bench, "meta.json")) as f:
        meta = json.load(f)
    facilities = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])
    infos = [build_layout_info(facilities, flow, str_to_genes(g)) for g in layouts.genes]
    ids = list(layouts.layout_id)
    source = layouts.set_index("layout_id").source

    MODELS[:] = [m for m in MODELS if os.path.exists(os.path.join(PROJECT_ROOT, m[2]))]
    preds = {}
    for n in args.agents + args.extra_agents:
        for name, s1, s2, _, _ in MODELS:
            spec = (name, os.path.join(PROJECT_ROOT, s1), os.path.join(PROJECT_ROOT, s2))
            preds[(name, n)] = pd.Series(predict(spec, ids, infos, os.path.join(bench, "preds"), 1000, n), index=ids)

    rows, truth_mean = [], {}
    for n in args.agents:
        per_seed = truth_table(n, args.truth_dirs)
        if per_seed is None:
            continue
        per_seed = per_seed.reindex(ids).dropna()  # only layouts that finished on every seed
        truth = per_seed.mean(axis=1)
        truth_mean[n] = truth
        g = source.reindex(truth.index).values == "G"
        rows.append({"model": "RHCR_1seed", "N": n, "n": len(truth), "n_seeds": per_seed.shape[1],
                     "tau": one_seed_tau(per_seed), "tau_G": one_seed_tau(per_seed[g]),
                     "truth_mean": truth.mean(), "excluded": len(ids) - len(truth)})
        for name, *_ in MODELS:
            p = preds[(name, n)].reindex(truth.index)
            rows.append({"model": name, "N": n, "n": len(truth), "n_seeds": per_seed.shape[1],
                         "tau": stats.kendalltau(truth, p).statistic,
                         "tau_G": stats.kendalltau(truth[g], p[g]).statistic,
                         "mae": float(np.abs(p - truth).mean()), "bias": float((p - truth).mean()),
                         "pred_mean": p.mean(), "truth_mean": truth.mean()})
    for n in args.extra_agents:
        for name, *_ in MODELS:
            rows.append({"model": name, "N": n, "pred_mean": preds[(name, n)].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(bench, "nscan_metrics.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    plot(table, preds, truth_mean, source, bench)


def plot(table, preds, truth_mean, source, bench):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    plt.rcParams["figure.facecolor"] = SURFACE

    def style(ax, trained=True):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=8.5)
        if trained:
            for n in TRAINED:
                ax.axvline(n, color=AXIS, lw=1, ls=":", zorder=0)

    scat = [(name, label) for name, _, _, label, _ in MODELS if name in ("mNf_eta_s1N", "mNf_etaS_s1N")]
    fig, axes = plt.subplots(1, 2 + len(scat), figsize=(5 * (2 + len(scat)), 4.6))
    # (a) ranking
    ax = axes[0]
    style(ax)
    c = table[table.model == "RHCR_1seed"]
    ax.plot(c.N, c.tau, color=INK, lw=1.2, ls="--", marker="_", ms=12, label="RHCR 1回（雑音の上限）")
    for name, _, _, label, color in MODELS:
        t = table[(table.model == name) & table.tau.notna()]
        ax.plot(t.N, t.tau, color=color, lw=2.4 if name == "mNf_eta_s1N" else 1.6, marker="o", ms=6,
                markeredgecolor=SURFACE, label=label)
    ax.set_xlabel("台数（点線 = 学習した台数）", color=INK2, fontsize=9)
    ax.set_title("順位の一致 Kendall τ", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="upper right")
    # (b) level
    ax = axes[1]
    style(ax)
    ns = sorted(truth_mean)
    ax.plot(ns, [truth_mean[n].mean() for n in ns], color=INK, lw=2.2, marker="s", ms=6, label="真値（RHCR 5回の平均）")
    for name, _, _, label, color in MODELS:
        t = table[(table.model == name)].sort_values("N")
        ax.plot(t.N, t.pred_mean, color=color, lw=2.4 if name == "mNf_eta_s1N" else 1.6, marker="o", ms=5,
                markeredgecolor=SURFACE, label=label)
    ax.set_xlabel("台数", color=INK2, fontsize=9)
    ax.set_title("平均スループット（70・80台は予測だけ）", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="lower right")
    # (c, d) scatter at the largest N with truth
    n = max(truth_mean)
    truth = truth_mean[n]
    for ax, (name, label) in zip(axes[2:], scat):
        style(ax, trained=False)
        p = preds[(name, n)].reindex(truth.index)
        for s, color in (("R", "#898781"), ("N", "#1baf7a"), ("G", "#2a78d6")):
            m = source.reindex(truth.index).values == s
            ax.scatter(truth[m], p[m], s=12, color=color, alpha=0.7, lw=0, label=s)
        lo, hi = min(truth.min(), p.min()), max(truth.max(), p.max())
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.set_xlabel(f"真値（{n}台、RHCR 5回の平均）", color=INK2, fontsize=9)
        ax.set_ylabel("予測", color=INK2, fontsize=9)
        ax.set_title(f"{n}台：{label}", loc="left", fontsize=10.5, color=INK)
        ax.legend(fontsize=8, frameon=False, labelcolor=INK2, loc="upper left", title="ソース", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(bench, "nscan.png"), dpi=150)
    print(f"Saved: {bench}/nscan_metrics.csv, nscan.png")


if __name__ == "__main__":
    main()
