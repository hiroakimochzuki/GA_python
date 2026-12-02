"""Step 5: pick layouts from the GA's region as extra Stage 2 training data.

Reads the population dumps of surrogate GA runs (run_ga.py --dump_population_every,
population_log.csv), drops duplicates and every layout already in a benchmark
(so the benchmarks stay test data), samples --n of them and writes layouts.csv
in the benchmark format. Label them with build_benchmark.py evaluate under the
training-label conditions (30 agents, 5000 steps), e.g.

  python bench/build_ga_trainset.py --out_dir bench/data/ga_train
  python bench/build_benchmark.py evaluate --out_dir bench/data/ga_train --agents 30 --seeds 1 \\
      --target_step 5000 --checkpoints 1000 --workers 24

group_id is the GA run, so a whole run can be held out for validation.
"""

import argparse
import csv
import glob
import json
import os
import random
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from bench.build_benchmark import LAYOUT_FIELDS, build_layout_info, str_to_genes
import src.facility as facility


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dumps", default="result_step5/gadata_s*/population_log.csv")
    parser.add_argument("--exclude", nargs="*", default=["bench/data/v1", "bench/data/step4", "bench/data/a2"],
                        help="Benchmark dirs whose layouts must not be used for training")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--facilities", default=os.path.join(PROJECT_ROOT, "dataset/facilities_2_3.yaml"))
    parser.add_argument("--flows", default=os.path.join(PROJECT_ROOT, "dataset/flows_2_3.yaml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    layouts_path = os.path.join(args.out_dir, "layouts.csv")
    if os.path.exists(layouts_path) and not args.overwrite:
        sys.exit(f"{layouts_path} already exists (use --overwrite to rebuild it)")

    excluded = set()
    for d in args.exclude:
        with open(os.path.join(PROJECT_ROOT, d, "layouts.csv")) as f:
            excluded |= {tuple(str_to_genes(r["genes"])) for r in csv.DictReader(f)}

    facilities = facility.load_facilities_from_file(args.facilities)
    flow = facility.load_flow_pair_from_file(args.flows)
    candidates = {}  # genes -> (run, generation, rank, predicted fitness); first sighting kept
    n_rows = n_excluded = 0
    for path in sorted(glob.glob(os.path.join(PROJECT_ROOT, args.dumps))):
        run = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            for r in csv.DictReader(f):
                n_rows += 1
                key = tuple(str_to_genes(r["genes"]))
                if key in candidates:
                    continue
                if key in excluded:
                    n_excluded += 1
                    continue
                candidates[key] = (run, int(r["generation"]), int(r["rank"]), float(r["fitness"]))
    keys = [k for k in candidates if build_layout_info(facilities, flow, list(k)) is not None]
    print(f"{n_rows} dumped rows, {len(candidates)} distinct new layouts ({n_excluded} skipped as benchmark), "
          f"{len(keys)} valid")

    random.seed(args.seed)
    keys = random.sample(keys, min(args.n, len(keys)))
    keys.sort(key=lambda k: candidates[k][:3])
    rows = []
    for k in keys:
        run, gen, rank, fit = candidates[k]
        rows.append({"layout_id": f"T{len(rows):05d}", "source": "T", "group_id": run, "parent_id": "",
                     "origin": f"{run}/gen{gen}/rank{rank}/pred{-fit:.4f}", "genes": " ".join(map(str, k))})

    os.makedirs(args.out_dir, exist_ok=True)
    with open(layouts_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LAYOUT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"created_at": datetime.now().isoformat(timespec="seconds"),
                   "command": " ".join([sys.executable] + sys.argv),
                   "args": vars(args)}, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(rows)} layouts to {layouts_path}")


if __name__ == "__main__":
    main()
