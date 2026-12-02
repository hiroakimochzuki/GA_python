"""Write the layouts of the RHCR seed-variance study (bench/data/seedvar/a30/).

Six layouts evaluated at 30 agents, taken from existing benchmarks (all with
facilities_2_3 / flows_2_3). In brackets: mean and sd over RHCR seeds 1-5 at
1000 steps in those benchmarks.
  mNfes_30_s5_g499   surrogate GA (mNfes, 30 agents) final best   [2.697, 0.011]
  RHCR_s2_g499       RHCR-fitness GA (30 agents) final best        [2.668, 0.038]
  R01707             random layout, 90th percentile of random      [2.208, 0.020]
  R01691             random layout, median of random               [1.612, 0.134]
  R01615             random layout, median, one seed collapsed     [1.613, 0.857]
  mNfok_30_s1_g300   GA layout, one seed collapsed                 [2.097, 1.074]
Run evaluation afterwards with bench/build_benchmark.py evaluate (bench/run_seedvar.sh).

  python bench/seedvar_layouts.py
"""
import argparse, csv, os, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUTS = [("step4", "mNfes_30_s5_g499"), ("step4", "RHCR_s2_g499"), ("v1", "R01707"),
           ("v1", "R01691"), ("v1", "R01615"), ("step4", "mNfok_30_s1_g300")]
FIELDS = ["layout_id", "source", "group_id", "parent_id", "origin", "genes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "bench/data/seedvar/a30"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for bench, lid in LAYOUTS:
        with open(os.path.join(ROOT, "bench/data", bench, "layouts.csv")) as f:
            row = next(r for r in csv.DictReader(f) if r["layout_id"] == lid)
        rows.append({k: row[k] for k in FIELDS})
    with open(os.path.join(args.out_dir, "layouts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    shutil.copyfile(os.path.join(ROOT, "bench/data/step4/meta.json"), os.path.join(args.out_dir, "meta.json"))
    print(args.out_dir, [r["layout_id"] for r in rows])


if __name__ == "__main__":
    main()
