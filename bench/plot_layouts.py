"""Draw benchmark layouts side by side (obstacles, Induct and Eject cells).

Example:
  python bench/plot_layouts.py --bench_dir bench/data/a2 --ids flp_s1 flp_s2 sur30_s1 sur30_s2 \
      --summary bench/data/a2/summary.csv --out bench/data/a2/layouts.png
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.facility as facility
from build_benchmark import build_layout_info, str_to_genes
from src.flow_cost import station_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench_dir", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--summary", default=None,
                        help="CSV indexed by layout_id; columns mean10/mean30/mean50/uniform_sp go in the titles")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(os.path.join(args.bench_dir, "meta.json")) as f:
        meta = json.load(f)["args"]
    facilities = facility.load_facilities_from_file(meta["facilities"])
    flow = facility.load_flow_pair_from_file(meta["flows"])
    layouts = pd.read_csv(os.path.join(args.bench_dir, "layouts.csv"), dtype=str).set_index("layout_id")
    summary = pd.read_csv(args.summary, index_col=0) if args.summary else None

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(args.ids), figsize=(3.3 * len(args.ids), 3.8))
    for ax, lid in zip(np.atleast_1d(axes), args.ids):
        info = build_layout_info(facilities, flow, str_to_genes(layouts.genes[lid]))
        grid = np.zeros(info["grid_size"])
        for cell in info["obstacles"]:
            grid[cell] = 1
        ax.imshow(grid.T, origin="lower", cmap="Greys", vmin=0, vmax=1.6)
        inducts, ejects = station_cells(info)
        ax.scatter([c[0] for c in inducts], [c[1] for c in inducts], marker="o", c="tab:green", s=22, label="Induct")
        ax.scatter([c[0] for c in ejects], [c[1] for c in ejects], marker="s", c="tab:orange", s=22, label="Eject")
        title = lid
        if summary is not None and lid in summary.index:
            s = summary.loc[lid]
            title += f"\nd={s.uniform_sp:.2f}  TP10/30/50 = {s.mean10:.2f}/{s.mean30:.2f}/{s.mean50:.2f}"
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
