"""Build a fixed ground-truth benchmark of layouts evaluated with RHCR.

Two subcommands, run in order:

  layouts   Pick the layouts and write layouts.csv. Three sources:
              R  random valid layouts (same distribution as the training data)
              G  best-of-generation layouts from existing GA runs (result/*/evolution_log.csv)
              N  neighbours: G layouts after one GA mutation (parent + children form a group)
  evaluate  Run RHCR on every (layout, num_agents, rhcr_seed) and append to results.csv.
            Rows already in results.csv are skipped, so an interrupted run can be resumed.

Example:
  python bench/build_benchmark.py layouts  --out_dir bench/data/v1
  python bench/build_benchmark.py evaluate --out_dir bench/data/v1 --agents 10 30 50 --seeds 1 2 3 4 5 --workers 16
"""

import argparse
import csv
import glob
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import src.discrete as discrete
import src.evaluator as evaluator
import src.facility as facility
import src.mapf_problem as mapf_problem
from src.ga import GeneticAlgorithm

LAYOUT_FIELDS = ["layout_id", "source", "group_id", "parent_id", "origin", "genes"]
# target_step: horizon the completed tasks are counted up to.
# sim_time:    length of the RHCR run the row comes from (>= target_step when the
#              row is a checkpoint of a longer run; runtime/cost/wall are for the whole run).
RESULT_FIELDS = ["layout_id", "num_agents", "rhcr_seed", "solver", "target_step", "sim_time",
                 "status", "completed_tasks", "throughput", "total_runtime", "total_cost", "wall_seconds"]


def genes_to_str(genes):
    return " ".join(map(str, genes))


def str_to_genes(s):
    return [int(v) for v in s.split()]


def build_layout_info(facilities, flow, genes):
    """Return layout_info for a valid layout, or None."""
    poses = discrete.genes_to_grid_poses(genes)
    if discrete.has_collision(facilities, poses):
        return None
    layout = discrete.to_continuous_layout(facilities, poses)
    return mapf_problem.create_layout(layout, flow, discrete.CELL_SIZE)


def image_to_layout_info(img):
    """layout_info of a model-input image (obstacle / source / goal channels,
    indexed [x, y]; src.surrogate.layout_info_to_model_input). Used for the
    CNN training layouts, which exist only as images. Sources and goals are
    paired in sorted order: RHCR only uses which cells are Induct / Eject
    (convert_to_grid), so the pairing changes the station ids but not the task
    distribution."""
    img = np.asarray(img)
    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)
    cells = [sorted(map(tuple, np.argwhere(img[..., c] > 0.5).tolist())) for c in range(3)]
    obstacles, sources, goals = set(cells[0]), cells[1], cells[2]
    if not sources or not goals:
        return None
    n = max(len(sources), len(goals))
    agents = [(sources[i % len(sources)], goals[i % len(goals)]) for i in range(n)]
    return {"obstacles": obstacles, "agents": agents, "io_locations": sources + goals,
            "grid_size": tuple(img.shape[:2])}


_IMAGES = {}


def layout_info_of(row, facilities, flow, meta):
    """layout_info of a layouts.csv row: from its genes, or for "img:<index>"
    rows from the image pickle named in meta.json (args.image_pkl). When meta
    also names the original grids (args.grid_dir, args.map_names_pkl), RHCR
    runs on <grid_dir>/<name>/<name>.grid itself."""
    if row["genes"].startswith("img:"):
        import pickle
        args = meta["args"]
        i = int(row["genes"][4:])
        if "images" not in _IMAGES:
            with open(args["image_pkl"], "rb") as f:
                _IMAGES["images"] = np.asarray(pickle.load(f))
            if args.get("map_names_pkl"):
                with open(args["map_names_pkl"], "rb") as f:
                    _IMAGES["names"] = pickle.load(f)
        info = image_to_layout_info(_IMAGES["images"][i])
        if info is not None and args.get("grid_dir"):
            name = _IMAGES["names"][i]
            info["grid_file"] = os.path.join(args["grid_dir"], name, f"{name}.grid")
        return info
    info = build_layout_info(facilities, flow, str_to_genes(row["genes"]))
    if info is not None and row.get("directions"):
        # One-way aisles (src/direction.py): "rule:..." or "segs:..."
        from src.direction import apply_spec
        info = apply_spec(info, row["directions"])
    return info


def load_layouts(out_dir):
    with open(os.path.join(out_dir, "layouts.csv")) as f:
        return list(csv.DictReader(f))


def read_ga_best_genes(log_glob, num_genes):
    """Yield (run_name, generation, genes) for every row of the matching evolution logs."""
    for path in sorted(glob.glob(os.path.join(PROJECT_ROOT, log_glob))):
        run_name = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0] == "generation":
                    continue
                genes_str = row[-1].strip()
                try:
                    genes = str_to_genes(genes_str)
                except ValueError:
                    continue
                if len(genes) == num_genes:
                    yield run_name, row[0], genes


def cmd_layouts(args):
    os.makedirs(args.out_dir, exist_ok=True)
    layouts_path = os.path.join(args.out_dir, "layouts.csv")
    if os.path.exists(layouts_path) and not args.overwrite:
        sys.exit(f"{layouts_path} already exists (use --overwrite to rebuild it)")

    random.seed(args.seed)
    # Reuse the GA's own random generation and mutation so neighbours are
    # exactly the moves the GA makes. Nothing is evaluated through it.
    ga = GeneticAlgorithm(
        facilities_path=args.facilities, flows_path=args.flows,
        pop_size=args.n_random, generations=1, pc=0.0,
        pm_swap=args.pm_swap, pm_pose=args.pm_pose, tournament_size=2, elite_size=0,
        lifelong_exe=args.lifelong_exe, metric="throughput", target_step=1000,
        cache_file=None, output_dir=args.out_dir, seed=args.seed, solver="PBS",
        disable_cache=True,
    )
    num_genes = 3 * len(ga.facilities)
    seen = set()
    rows = []

    def add(source, group_id, parent_id, origin, genes):
        key = tuple(genes)
        if key in seen:
            return None
        seen.add(key)
        layout_id = f"{source}{len(rows):05d}"
        rows.append({"layout_id": layout_id, "source": source, "group_id": group_id,
                     "parent_id": parent_id, "origin": origin, "genes": genes_to_str(genes)})
        return layout_id

    # G: best-of-generation layouts from earlier GA runs
    ga_candidates = {}
    for run_name, gen, genes in read_ga_best_genes(args.ga_logs, num_genes):
        if tuple(genes) not in ga_candidates and build_layout_info(ga.facilities, ga.flow, genes) is not None:
            ga_candidates[tuple(genes)] = (run_name, gen)
    ga_keys = list(ga_candidates)
    random.shuffle(ga_keys)
    g_ids = []
    for key in ga_keys[:args.n_ga]:
        run_name, gen = ga_candidates[key]
        layout_id = add("G", f"G:{run_name}", "", f"{run_name}/gen{gen}", list(key))
        if layout_id:
            g_ids.append((layout_id, list(key)))
    print(f"G: {len(g_ids)} layouts (from {len(ga_candidates)} unique valid GA best layouts)")

    # N: one-mutation neighbours of some G layouts
    n_count = 0
    for parent_id, parent_genes in random.sample(g_ids, min(args.n_parents, len(g_ids))):
        children = 0
        attempts = 0
        while children < args.n_neighbors and attempts < 1000:
            attempts += 1
            child = ga.mutate(parent_genes)
            if child == parent_genes or build_layout_info(ga.facilities, ga.flow, child) is None:
                continue
            if add("N", f"N:{parent_id}", parent_id, "mutate", child):
                children += 1
        n_count += children
    print(f"N: {n_count} layouts around {min(args.n_parents, len(g_ids))} parents")

    # R: random valid layouts
    r_count = 0
    for genes in ga.generate_initial_population():
        if add("R", "R", "", "random", genes):
            r_count += 1
    print(f"R: {r_count} layouts")

    with open(layouts_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LAYOUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"created_at": datetime.now().isoformat(timespec="seconds"),
                   "command": " ".join([sys.executable] + sys.argv),
                   "args": {k: v for k, v in vars(args).items() if k != "func"}},
                  f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(rows)} layouts to {layouts_path}")


def migrate_results(results_path):
    """Add the sim_time column to a results.csv written before it existed."""
    if not os.path.exists(results_path):
        return
    with open(results_path) as f:
        reader = csv.DictReader(f)
        if "sim_time" in reader.fieldnames:
            return
        rows = list(reader)
    for row in rows:
        row["sim_time"] = row["target_step"]
    tmp_path = results_path + ".tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, results_path)
    print(f"Added sim_time column to {len(rows)} rows of {results_path}")


def cmd_evaluate(args):
    with open(os.path.join(args.out_dir, "meta.json")) as f:
        meta = json.load(f)
    facilities = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])
    layouts = load_layouts(args.out_dir)
    if args.limit:
        layouts = layouts[:args.limit]
    if 0 in args.seeds and 1 in args.seeds:
        # RHCR calls srand(seed), and glibc treats srand(0) as srand(1).
        print("Warning: --seeds 0 and 1 give identical RHCR runs; dropping 0.")
        args.seeds = [s for s in args.seeds if s != 0]

    results_path = os.path.join(args.out_dir, "results.csv")
    migrate_results(results_path)
    done = set()
    if os.path.exists(results_path):
        with open(results_path) as f:
            # A checkpoint of a longer run counts as done: the first N steps of
            # a run match an N-step run exactly (checked on 80 runs, 2026-10-27).
            for row in csv.DictReader(f):
                if (row["solver"] == args.solver and int(row["target_step"]) == args.target_step
                        and int(row["sim_time"]) >= args.target_step):
                    done.add((row["layout_id"], int(row["num_agents"]), int(row["rhcr_seed"])))
    checkpoints = sorted(c for c in set(args.checkpoints) if c < args.target_step)

    # --heatmaps: also save the Stage 1 labels of each run to
    # heatmaps/a<N>_s<seed>/<layout_id>.npy ((path, stay), indexed [x, y]).
    # A run is then to do while its heatmap file is missing, even if its
    # throughput is already in results.csv; such reruns are written to
    # heatmaps/rerun_check.csv instead, to confirm they reproduce results.csv.
    def heatmap_file(layout_id, a, s):
        return os.path.join(args.out_dir, "heatmaps", f"a{a}_s{s}", f"{layout_id}.npy")

    def to_do(layout_id, a, s):
        if args.heatmaps:
            return not os.path.exists(heatmap_file(layout_id, a, s))
        return (layout_id, a, s) not in done

    # Seed-major order: one full pass (all layouts x all agent counts) per seed,
    # so a partial run is already usable.
    jobs = [(layout, a, s) for s in args.seeds for a in args.agents for layout in layouts
            if to_do(layout["layout_id"], a, s)]
    print(f"{len(jobs)} runs to do ({len(done)} already in {results_path})")
    if not jobs:
        return

    tmp_dir = os.path.join(args.out_dir, "tmp")
    evaluators = {a: evaluator.RHCREvaluator(lifelong_exe=args.lifelong_exe, tmp_dir=tmp_dir,
                                             solver=args.solver, num_agents=a, timeout=args.timeout)
                  for a in args.agents}
    lock = threading.Lock()
    new_file = not os.path.exists(results_path)
    out = open(results_path, "a", newline="")
    writer = csv.DictWriter(out, fieldnames=RESULT_FIELDS)
    if new_file:
        writer.writeheader()
    check_writer = None
    if args.heatmaps:
        check_path = os.path.join(args.out_dir, "heatmaps", "rerun_check.csv")
        os.makedirs(os.path.dirname(check_path), exist_ok=True)
        new_check = not os.path.exists(check_path)
        check_out = open(check_path, "a", newline="")
        check_writer = csv.DictWriter(check_out, fieldnames=RESULT_FIELDS)
        if new_check:
            check_writer.writeheader()

    def run(job):
        layout, a, s = job
        start = time.time()
        info = layout_info_of(layout, facilities, flow, meta)
        res = None
        if info is not None:
            res = evaluators[a].evaluate(info, f"{layout['layout_id']}_a{a}_s{s}",
                                         target_step=args.target_step, seed=s, checkpoints=checkpoints,
                                         heatmaps=args.heatmaps)
            if res and args.heatmaps and res.get("heatmaps") is not None:
                path = heatmap_file(layout["layout_id"], a, s)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.save(path, np.stack(res["heatmaps"]))
        base = {"layout_id": layout["layout_id"], "num_agents": a, "rhcr_seed": s,
                "solver": args.solver, "sim_time": args.target_step,
                "status": "ok" if res else ("invalid" if info is None else "failed"),
                "wall_seconds": round(time.time() - start, 3)}
        if res:
            base.update(total_runtime=res["total_runtime"], total_cost=res["total_cost"])
        counts = {args.target_step: res["completed_tasks"] if res else None}
        for c in checkpoints:
            counts[c] = res["completed_tasks_at"][c] if res else None
        rows = []
        for step, n in counts.items():
            row = dict(base, target_step=step)
            if n is not None:
                row.update(completed_tasks=n, throughput=n / step)
            rows.append(row)
        return rows

    start = time.time()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                rows = future.result()
                with lock:
                    key = (rows[0]["layout_id"], rows[0]["num_agents"], rows[0]["rhcr_seed"])
                    if check_writer is not None and key in done:
                        check_writer.writerows(rows)
                        check_out.flush()
                    else:
                        writer.writerows(rows)
                        out.flush()
                if i % 100 == 0 or i == len(jobs):
                    elapsed = time.time() - start
                    print(f"{i}/{len(jobs)} runs, {elapsed:.0f}s elapsed, "
                          f"~{elapsed / i * (len(jobs) - i):.0f}s left")
    finally:
        out.close()
        if check_writer is not None:
            check_out.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("layouts", help="Pick benchmark layouts and write layouts.csv")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--facilities", default=os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    p.add_argument("--flows", default=os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    p.add_argument("--ga_logs", default="result/*/evolution_log.csv",
                   help="Glob (relative to the project root) of GA logs used for source G")
    p.add_argument("--n_random", type=int, default=500)
    p.add_argument("--n_ga", type=int, default=1000)
    p.add_argument("--n_parents", type=int, default=100)
    p.add_argument("--n_neighbors", type=int, default=5)
    p.add_argument("--pm_swap", type=float, default=0.2, help="GA mutation setting used for source N")
    p.add_argument("--pm_pose", type=float, default=0.3, help="GA mutation setting used for source N")
    p.add_argument("--lifelong_exe", default="/home/suzlab/search/RHCR/lifelong")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_layouts)

    p = sub.add_parser("evaluate", help="Run RHCR on the benchmark layouts")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--agents", type=int, nargs="+", default=[10, 30, 50])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                   help="RHCR seeds. 0 and 1 give the same run (glibc srand); earlier GA runs used 0")
    p.add_argument("--solver", default="PBS")
    p.add_argument("--target_step", type=int, default=1000,
                   help="Length of each RHCR run (the surrogate training labels use 5000)")
    p.add_argument("--checkpoints", type=int, nargs="*", default=[],
                   help="Also record tasks completed by these earlier steps of the same run")
    p.add_argument("--timeout", type=int, default=3600, help="Wall-clock limit per RHCR run (seconds)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="Only the first N layouts (for testing)")
    p.add_argument("--heatmaps", action="store_true",
                   help="Also save the path/stay heatmaps (Stage 1 labels) of every run; reruns runs without them")
    p.add_argument("--lifelong_exe", default="/home/suzlab/search/RHCR/lifelong")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
