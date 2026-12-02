"""Step 2 / A1: how far the classical FLP cost explains throughput per agent count.

For every benchmark layout it computes the FLP costs of src/flow_cost.py and
compares them with the RHCR throughput (mean over seeds) for each agent count:
  - Kendall tau of -cost vs throughput
  - congestion efficiency = throughput / free-flow throughput (num_agents / uniform_sp)
  - collapse rate (efficiency < --collapse) per quartile of uniform_sp
Outputs <out_dir>/flp_costs.csv, flp_summary.csv and flp_scatter.png.

Example:
  python bench/analyze_flp.py --bench_dir bench/data/v1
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
from build_benchmark import build_layout_info, str_to_genes
from src.flow_cost import flow_costs


def load_costs(bench_dir, out_dir):
    path = os.path.join(out_dir, "flp_costs.csv")
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"layout_id": str}).set_index("layout_id")
    with open(os.path.join(bench_dir, "meta.json")) as f:
        meta = json.load(f)["args"]
    facilities = facility.load_facilities_from_file(meta["facilities"])
    flow = facility.load_flow_pair_from_file(meta["flows"])
    layouts = pd.read_csv(os.path.join(bench_dir, "layouts.csv"), dtype=str, keep_default_na=False)
    rows = []
    for lid, src, genes in zip(layouts.layout_id, layouts.source, layouts.genes):
        info = build_layout_info(facilities, flow, str_to_genes(genes))
        rows.append({"layout_id": lid, "source": src, **flow_costs(info)})
    costs = pd.DataFrame(rows).set_index("layout_id")
    costs.to_csv(path)
    return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench_dir", required=True)
    parser.add_argument("--out_dir", default=None, help="Default: <bench_dir>/flp")
    parser.add_argument("--solver", default="PBS")
    parser.add_argument("--target_step", type=int, default=1000)
    parser.add_argument("--collapse", type=float, default=0.5,
                        help="Efficiency below which a layout counts as collapsed")
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.join(args.bench_dir, "flp")
    os.makedirs(out_dir, exist_ok=True)

    costs = load_costs(args.bench_dir, out_dir)
    res = pd.read_csv(os.path.join(args.bench_dir, "results.csv"), dtype={"layout_id": str})
    res = res[(res.solver == args.solver) & (res.target_step == args.target_step) & (res.status == "ok")]
    per_seed = res.pivot_table(index=["num_agents", "layout_id"], columns="rhcr_seed", values="throughput")
    per_seed = per_seed.dropna()  # finished on every seed, as in eval_surrogate.py

    summary = []
    data = {}
    for n in sorted(per_seed.index.get_level_values(0).unique()):
        ps = per_seed.loc[n]
        d = costs.join(pd.DataFrame({"truth": ps.mean(axis=1), "seed_min": ps.min(axis=1)}), how="inner")
        d = d[np.isfinite(d.uniform_sp)]
        d["free_flow"] = n / d.uniform_sp
        d["eff"] = d.truth / d.free_flow
        data[n] = d
        quart = pd.qcut(d.uniform_sp, 4, labels=["Q1(short)", "Q2", "Q3", "Q4(long)"])
        row = {"num_agents": n, "n_layouts": len(d)}
        for col in ["pair_sp", "uniform_manh", "uniform_sp"]:
            row[f"tau_{col}"] = stats.kendalltau(-d[col], d.truth).statistic
        for src in ["R", "G"]:
            s = d[d.source == src]
            row[f"tau_uniform_sp_{src}"] = stats.kendalltau(-s.uniform_sp, s.truth).statistic
        row["eff_median"] = d.eff.median()
        row["eff_q10"] = d.eff.quantile(0.1)
        row["collapse_rate"] = (d.eff < args.collapse).mean()
        # Collapse on the worst seed: one bad run is what a robust layout must avoid
        row["collapse_rate_worst_seed"] = (d.seed_min / d.free_flow < args.collapse).mean()
        for q, g in d.groupby(quart, observed=True):
            row[f"collapse_{q}"] = (g.eff < args.collapse).mean()
            row[f"truth_{q}"] = g.truth.mean()
        best_flp = d.uniform_sp.idxmin()
        row["truth_of_flp_best"] = d.truth[best_flp]
        row["truth_best"] = d.truth.max()
        row["flp_rank_of_truth_best"] = int((d.uniform_sp < d.uniform_sp[d.truth.idxmax()]).sum()) + 1
        summary.append(row)

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, "flp_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summary.set_index("num_agents").T.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(data), figsize=(5 * len(data), 4.2), sharex=True)
    colors = {"R": "tab:gray", "G": "tab:red", "N": "tab:blue"}
    for ax, (n, d) in zip(np.atleast_1d(axes), data.items()):
        for src, g in d.groupby("source"):
            ax.scatter(g.uniform_sp, g.truth, s=6, alpha=0.5, c=colors.get(src, "k"), label=src)
        xs = np.linspace(d.uniform_sp.min(), d.uniform_sp.max(), 100)
        ax.plot(xs, n / xs, "k--", lw=1, label="free flow N/d")
        tau = stats.kendalltau(-d.uniform_sp, d.truth).statistic
        ax.set_title(f"{n} agents  (tau = {tau:.2f})")
        ax.set_xlabel("mean induct-eject distance (uniform_sp)")
        ax.set_ylabel("throughput (RHCR, mean of seeds)")
        ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "flp_scatter.png"), dpi=130)
    print(f"\nSaved: {out_dir}/flp_costs.csv, flp_summary.csv, flp_scatter.png")


if __name__ == "__main__":
    main()
