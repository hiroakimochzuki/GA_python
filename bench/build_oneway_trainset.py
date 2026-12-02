"""Training data for a direction-aware Stage 2: the GA-region layouts of
bench/data/ga_train, each with several one-way patterns (src/direction.py).

Per layout (seeded, reproducible):
  rr   a random rule (frac 0.2-1.0, min_len 2-5, random phases and axes)
  rs   random segments: a share p ~ U(0.1, 0.7) of the eligible segments
       one-way, each in a random direction
  n1   rr with one segment changed (what the GA's direction search tries)
  n2   rr with two segments changed
The two-way version of every layout is already labelled in bench/data/ga_train.
Rows are written with explicit segment directions ("segs:..."), repaired, so
RHCR and the trainer see exactly the same pattern.

Example:
  python bench/build_oneway_trainset.py --out_dir bench/data/oneway_train
  python bench/build_benchmark.py evaluate --out_dir bench/data/oneway_train --agents 30 --seeds 1 --workers 24
"""

import argparse
import csv
import json
import os
import random
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "bench"))

import src.facility as facility  # noqa: E402
from src import direction  # noqa: E402
from build_benchmark import build_layout_info, str_to_genes  # noqa: E402


def random_rule(rng):
    return direction.RuleParams(frac=rng.choice([0.2, 0.4, 0.6, 0.8, 1.0]), min_len=rng.randint(2, 5),
                                phase_h=rng.randint(0, 1), phase_v=rng.randint(0, 1),
                                axes=rng.choice(["hv", "hv", "h", "v"]))


def changed(dirs, eligible, rng, n):
    new = list(dirs)
    cand = [i for i, ok in enumerate(eligible) if ok]
    for i in rng.sample(cand, min(n, len(cand))):
        new[i] = rng.choice([d for d in (-1, 0, 1) if d != new[i]])
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src_dir", default=os.path.join(PROJECT_ROOT, "bench/data/ga_train"))
    parser.add_argument("--out_dir", default=os.path.join(PROJECT_ROOT, "bench/data/oneway_train"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(os.path.join(args.src_dir, "meta.json")) as f:
        meta = json.load(f)
    fac = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])
    with open(os.path.join(args.src_dir, "layouts.csv")) as f:
        layouts = list(csv.DictReader(f))

    rng = random.Random(args.seed)
    rows = []
    for row in layouts:
        info = build_layout_info(fac, flow, str_to_genes(row["genes"]))
        if info is None:
            continue
        dl = direction.DirectedLayout(info)
        rule_dirs, _ = dl.rule(random_rule(rng))
        p = rng.uniform(0.1, 0.7)
        rand_dirs = [rng.choice((-1, 1)) if ok and rng.random() < p else 0 for ok in dl.eligible]
        variants = {"rr": rule_dirs, "rs": rand_dirs,
                    "n1": changed(rule_dirs, dl.eligible, rng, 1), "n2": changed(rule_dirs, dl.eligible, rng, 2)}
        for tag, dirs in variants.items():
            dirs, _ = dl.apply(dirs)
            rows.append({"layout_id": f"{row['layout_id']}_{tag}", "source": tag, "group_id": row["group_id"],
                         "parent_id": row["layout_id"], "origin": row["origin"], "genes": row["genes"],
                         "directions": "segs:" + " ".join(map(str, dirs))})

    os.makedirs(args.out_dir, exist_ok=True)
    meta = dict(meta, command=" ".join(sys.argv), args=dict(meta["args"], **vars(args)))
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "layouts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows ({len(layouts)} layouts) -> {args.out_dir}/layouts.csv")


if __name__ == "__main__":
    main()
