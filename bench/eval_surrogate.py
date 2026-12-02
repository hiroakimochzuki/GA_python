"""Score surrogate models on the RHCR benchmark built by build_benchmark.py.

The ground truth of a layout is its throughput averaged over the RHCR seeds.
With --flp the classical FLP costs (src/flow_cost.py) are scored too.
For every model the metrics of src/rank_metrics.py are reported per layout
source (R / G / N / all). When at least 3 seeds exist, an extra row
"RHCR_1seed" uses one seed's run as the "prediction" of the mean of the other
seeds: it shows how well a single simulation orders layouts (noise ceiling).

Example:
  python bench/eval_surrogate.py --bench_dir bench/data/v1 --num_agents 30 \
      --model filtered:model/filtered_heatmap_predictor.keras:model/filtered_throughput_predictor.keras \
      --model all:model/all_heatmap_predictor.keras:model/all_throughput_predictor.keras \
      --train_layouts_pkl /media/suzlab/SSD_2TB/ifloat/notebooks/data_set/training_label/from_grid/connect_all_layout_3ch.pkl
"""

import argparse
import hashlib
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.facility as facility
from build_benchmark import build_layout_info, str_to_genes
from src.flow_cost import flow_costs
from src.ga import _file_digest
from src.rank_metrics import evaluate_predictions, pairwise_accuracy, top_pairwise_accuracy


def load_truth(bench_dir, num_agents, solver, target_step, sim_time=None):
    """Per-layout mean throughput over seeds, plus the (layout x seed) table.

    A (layout, seed) may have several rows for the same target_step (a direct
    run and a checkpoint of a longer run); they are averaged unless sim_time
    picks one run length.
    """
    res = pd.read_csv(os.path.join(bench_dir, "results.csv"))
    res = res[(res.num_agents == num_agents) & (res.solver == solver) & (res.target_step == target_step)]
    if sim_time is not None:
        res = res[res.sim_time == sim_time]
    n_failed = int((res.status != "ok").sum())
    res = res[res.status == "ok"]
    per_seed = res.pivot_table(index="layout_id", columns="rhcr_seed", values="throughput")
    # Only layouts that finished on every seed, so all truths average the same seeds
    per_seed = per_seed.dropna()
    return per_seed, n_failed


def layout_images(layout_infos):
    from src.surrogate import layout_info_to_model_input
    return np.stack([layout_info_to_model_input(li) for li in layout_infos])


def image_hash(img):
    return hashlib.sha1(np.ascontiguousarray(img > 0.5).tobytes()).hexdigest()


def predict(model_spec, layout_ids, layout_infos, cache_dir, target_step, num_agents):
    """Predicted throughput for each layout; cached per model contents (and per
    number of agents for models that take it as an input)."""
    from src.surrogate import SurrogateEvaluator
    name, heatmap_path, throughput_path = model_spec
    evaluator = SurrogateEvaluator(heatmap_path, throughput_path, target_step=target_step, batch_size=128,
                                   num_agents=num_agents)
    digest = _file_digest(heatmap_path, throughput_path)
    suffix = f"_a{num_agents}" if evaluator.agents_input else ""
    cache_path = os.path.join(cache_dir, f"{name}_{digest}{suffix}.csv")
    cached = {}
    if os.path.exists(cache_path):
        cached = pd.read_csv(cache_path).set_index("layout_id")["pred_throughput"].to_dict()
    todo = [i for i, lid in enumerate(layout_ids) if lid not in cached]
    if todo:
        results = evaluator.evaluate_batch([layout_infos[i] for i in todo])
        for i, r in zip(todo, results):
            cached[layout_ids[i]] = r["completed_tasks"] / target_step
        os.makedirs(cache_dir, exist_ok=True)
        pd.DataFrame({"layout_id": list(cached), "pred_throughput": list(cached.values())}).to_csv(cache_path, index=False)
    return np.array([cached[lid] for lid in layout_ids])


def score_subsets(table, pred_col, truth_col, topk, margin):
    rows = []
    # R / G / N first (build_benchmark.py), then any other source label
    others = sorted(set(table.source) - {"R", "G", "N"})
    for subset in ["all", "R", "G", "N"] + others:
        t = table if subset == "all" else table[table.source == subset]
        if len(t) < 2:
            continue
        # "all" holds each N parent twice (in its G group and its N group):
        # count it once for set-level metrics, keep both copies for pairs.
        t_set = t[~t.dup] if subset == "all" else t
        m = evaluate_predictions(t_set[truth_col].values, t_set[pred_col].values, t_set["group"].values,
                                 topk=topk, margin=margin)
        m["pair_acc"], m["n_pairs"] = pairwise_accuracy(t[truth_col].values, t[pred_col].values,
                                                        t["group"].values, margin=margin)
        m["pair_acc_top25"], m["n_pairs_top25"] = top_pairwise_accuracy(
            t[truth_col].values, t[pred_col].values, t["group"].values, top_frac=0.25, margin=margin)
        rows.append({"subset": subset, **m})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench_dir", required=True)
    parser.add_argument("--num_agents", type=int, default=30)
    parser.add_argument("--solver", default="PBS")
    parser.add_argument("--target_step", type=int, default=1000,
                        help="Horizon the true throughput is counted over (training labels use 5000)")
    parser.add_argument("--sim_time", type=int, default=None,
                        help="Only use rows from RHCR runs of this length (default: any)")
    parser.add_argument("--model", action="append", default=[],
                        help="NAME:HEATMAP_MODEL:THROUGHPUT_MODEL (repeatable)")
    parser.add_argument("--surrogate_step", type=int, default=None,
                        help="Horizon of the surrogate's completed-task output (default: --target_step)")
    parser.add_argument("--train_layouts_pkl", default=None,
                        help="Training layouts (N,18,18,3); benchmark layouts found in it are flagged")
    parser.add_argument("--exclude_train", action="store_true",
                        help="Drop benchmark layouts that also appear in the training layouts")
    parser.add_argument("--flp", action="store_true",
                        help="Also score the classical FLP costs of src/flow_cost.py as predictors")
    parser.add_argument("--topk", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--margin", type=float, default=0.0,
                        help="Skip pairs whose true throughputs differ by no more than this")
    parser.add_argument("--out", default=None, help="CSV for the metric table (default: <bench_dir>/eval_a<agents>.csv)")
    args = parser.parse_args()

    with open(os.path.join(args.bench_dir, "meta.json")) as f:
        meta = json.load(f)
    facilities = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])

    layouts = pd.read_csv(os.path.join(args.bench_dir, "layouts.csv"), dtype=str, keep_default_na=False)
    per_seed, n_failed = load_truth(args.bench_dir, args.num_agents, args.solver, args.target_step, args.sim_time)
    seeds = list(per_seed.columns)
    table = layouts.set_index("layout_id").loc[per_seed.index.intersection(layouts.layout_id)].reset_index()
    table["truth"] = per_seed.loc[table.layout_id].mean(axis=1).values

    # Pair groups: an N group is its parent plus the parent's mutants
    table["group"] = table.group_id
    is_parent = table.layout_id.isin(set(table.parent_id))
    parents = table[is_parent].copy()
    parents["group"] = "N:" + parents.layout_id
    parents["source"] = "N"
    table["dup"] = False
    parents["dup"] = True  # second copy of a G layout, only used for N groups
    table = pd.concat([table, parents], ignore_index=True)

    infos = [build_layout_info(facilities, flow, str_to_genes(g)) for g in table.genes]
    if args.train_layouts_pkl:
        with open(args.train_layouts_pkl, "rb") as f:
            train = np.asarray(pickle.load(f))
        if train.ndim == 4 and train.shape[1] == 3:
            train = train.transpose(0, 2, 3, 1)
        train_hashes = {image_hash(img) for img in train}
        table["in_train"] = [image_hash(img) in train_hashes for img in layout_images(infos)]
        print("Benchmark layouts also in the training data:")
        print(table[~table.dup].groupby("source").in_train.agg(["sum", "count"]).to_string())
        if args.exclude_train:
            keep = ~table.in_train.values
            table = table[keep].reset_index(drop=True)
            infos = [info for info, k in zip(infos, keep) if k]

    print(f"\nnum_agents={args.num_agents}, seeds={seeds}, layouts={int((~table.dup).sum())} "
          f"(failed runs dropped: {n_failed})")
    seed_std = per_seed.std(axis=1, ddof=1) if len(seeds) > 1 else pd.Series(dtype=float)
    if len(seed_std):
        print(f"Std of throughput across seeds (per layout): median={seed_std.median():.4f}, "
              f"90%={seed_std.quantile(0.9):.4f}  -> candidates for --margin")

    rows = []
    surrogate_step = args.surrogate_step or args.target_step
    for spec in args.model:
        spec = spec.split(":")
        if len(spec) != 3:
            sys.exit(f"--model must be NAME:HEATMAP:THROUGHPUT, got {':'.join(spec)}")
        table[f"pred_{spec[0]}"] = predict(spec, list(table.layout_id), infos,
                                           os.path.join(args.bench_dir, "preds"), surrogate_step, args.num_agents)
        for r in score_subsets(table, f"pred_{spec[0]}", "truth", args.topk, args.margin):
            rows.append({"predictor": spec[0], **r})

    if args.flp:
        # Classical FLP costs as predictors (lower cost = better layout).
        # FLP_sp is the free-flow throughput num_agents / uniform_sp, so its
        # MAE and R2 are in throughput units; the other two are only orders.
        costs = pd.DataFrame([flow_costs(info) for info in infos])
        flp_preds = {
            "FLP_pair": -costs.pair_sp.values,
            "FLP_manh": -costs.uniform_manh.values,
            "FLP_sp": args.num_agents / costs.uniform_sp.values,
        }
        for name, pred in flp_preds.items():
            table[f"pred_{name}"] = pred
            for r in score_subsets(table, f"pred_{name}", "truth", args.topk, args.margin):
                rows.append({"predictor": name, **r})

    if len(seeds) >= 3:
        # One seed predicts the mean of the remaining seeds, averaged over the choice of seed
        ref_rows = []
        for s in seeds:
            others = [o for o in seeds if o != s]
            table["pred_seed"] = per_seed.loc[table.layout_id, s].values
            table["truth_others"] = per_seed.loc[table.layout_id, others].mean(axis=1).values
            ref_rows.extend(score_subsets(table, "pred_seed", "truth_others", args.topk, args.margin))
        ref = pd.DataFrame(ref_rows).groupby("subset", sort=False).mean(numeric_only=True).reset_index()
        for r in ref.to_dict("records"):
            rows.append({"predictor": "RHCR_1seed", **r})

    if not rows:
        print("Nothing to score (no --model given and fewer than 3 seeds).")
        return
    out = pd.DataFrame(rows)
    out_path = args.out or os.path.join(args.bench_dir, f"eval_a{args.num_agents}.csv")
    out.to_csv(out_path, index=False)
    cols = ["predictor", "subset", "n", "mae", "r2", "kendall_tau", "spearman", "pair_acc", "n_pairs",
            "pair_acc_top25"] \
        + [f"top{k}_prec" for k in args.topk] + ["regret@1", "regret@1_rel"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n" + out[cols].to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
