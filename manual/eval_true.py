"""GA の最良レイアウトの「真のスループット」を測る。

3つの GA は適応度の中身が違う（シグモイド = 予測値、A* = 衝突を無視した値、RHCR = シード1の1回分）
ので、比べるときは同じ物差しで測り直す：RHCR（PBS、1000 ステップ）を RHCR シード 1〜5 で回し、
完了タスク数 / 1000 の平均をとる。失敗した回は 0 として平均に入れる（bench/analyze_astar.py と同じ）。

使い方（GA_python で）:
  python manual/eval_true.py result_manual/sigmoid_a30_s1 result_manual/astar_a30_s1
  python manual/eval_true.py result/out_pbs100_a30_seed1 --agents 30   # run_config.json のない古い結果
オプション:
  --agents N        台数（既定: 各フォルダの run_config.json の num_agents）
  --seeds 1 2 3 4 5 RHCR シード
  --workers 5       RHCR を同時にいくつ走らせるか
  --csv FILE        結果を CSV にも書く（既定: 画面だけ）
結果は各フォルダの true_throughput.csv にも保存する（次回は測り直さずそれを読む。--redo で測り直し）。
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.discrete as discrete  # noqa: E402
import src.evaluator as evaluator  # noqa: E402
import src.facility as facility  # noqa: E402
import src.mapf_problem as mapf_problem  # noqa: E402

STEPS = 1000
FIELDS = ["num_agents", "rhcr_seed", "status", "completed_tasks", "throughput", "wall_seconds"]


def read_run(d, agents):
    """(genes, num_agents, facilities, flows, GA fitness or None) of one GA output folder."""
    cfg = {}
    if os.path.exists(os.path.join(d, "run_config.json")):
        cfg = json.load(open(os.path.join(d, "run_config.json")))
    a = cfg.get("args", {})
    n = agents or a.get("num_agents")
    if n is None:
        sys.exit(f"{d}: run_config.json がないので --agents で台数を指定してください")
    genes = json.load(open(os.path.join(d, "best_genes.txt")))
    fac = a.get("facilities", os.path.join(ROOT, "dataset/facilities_2_3.yaml"))
    flo = a.get("flows", os.path.join(ROOT, "dataset/flows_2_3.yaml"))
    return genes, int(n), fac, flo, cfg.get("best_fitness")


def layout_info_of(genes, fac, flo):
    facilities = facility.load_facilities_from_file(fac)
    flow = facility.load_flow_pair_from_file(flo)
    poses = discrete.genes_to_grid_poses(genes[:3 * len(facilities)])
    if discrete.has_collision(facilities, poses):
        return None
    layout = discrete.to_continuous_layout(facilities, poses)
    return mapf_problem.create_layout(layout, flow, discrete.CELL_SIZE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+", help="GA の出力フォルダ（best_genes.txt があるところ）")
    p.add_argument("--agents", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--timeout", type=int, default=3600, help="RHCR 1回の制限時間（秒）")
    p.add_argument("--lifelong_exe", default="/home/suzlab/search/RHCR/lifelong")
    p.add_argument("--csv", default=None)
    p.add_argument("--redo", action="store_true", help="true_throughput.csv があっても測り直す")
    args = p.parse_args()
    if 0 in args.seeds and 1 in args.seeds:
        print("注意: RHCR シード 0 と 1 は同じ実行になる（srand(0) = srand(1)）ので 0 を外します")
        args.seeds = [s for s in args.seeds if s != 0]

    summary = []
    for d in args.dirs:
        d = d.rstrip("/")
        genes, n, fac, flo, fitness = read_run(d, args.agents)
        out_csv = os.path.join(d, "true_throughput.csv")
        rows = {}
        if os.path.exists(out_csv) and not args.redo:
            for r in csv.DictReader(open(out_csv)):
                if int(r["num_agents"]) == n:
                    rows[int(r["rhcr_seed"])] = r
        todo = [s for s in args.seeds if s not in rows]
        if todo:
            info = layout_info_of(genes, fac, flo)
            ev = evaluator.RHCREvaluator(lifelong_exe=args.lifelong_exe, tmp_dir=os.path.join(d, "tmp_true"),
                                         solver="PBS", num_agents=n, timeout=args.timeout)

            def run(s):
                t0 = time.time()
                res = ev.evaluate(info, f"true_a{n}_s{s}", target_step=STEPS, seed=s) if info else None
                ct = res["completed_tasks"] if res else 0
                return {"num_agents": n, "rhcr_seed": s, "status": "ok" if res else "failed",
                        "completed_tasks": ct, "throughput": ct / STEPS, "wall_seconds": round(time.time() - t0, 1)}

            print(f"{d}: {n} 台、RHCR シード {todo} を実行中…", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                for r in ex.map(run, todo):
                    rows[r["rhcr_seed"]] = r
            with open(out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows[s] for s in sorted(rows))
        tps = [float(rows[s]["throughput"]) for s in args.seeds]
        failed = sum(rows[s]["status"] != "ok" for s in args.seeds)
        summary.append({"dir": d, "num_agents": n, "ga_fitness": None if fitness is None else -fitness,
                        "true_mean": sum(tps) / len(tps), "true_min": min(tps), "true_max": max(tps),
                        "failed": failed, **{f"seed{s}": float(rows[s]["throughput"]) for s in args.seeds}})

    print(f"\n{'フォルダ':40s} {'台数':>4s} {'GA の値':>8s} {'真値(平均)':>10s} {'最小':>6s} {'最大':>6s} 失敗")
    for r in summary:
        ga = "-" if r["ga_fitness"] is None else f"{r['ga_fitness']:.3f}"
        print(f"{r['dir']:40s} {r['num_agents']:4d} {ga:>8s} {r['true_mean']:10.3f} "
              f"{r['true_min']:6.3f} {r['true_max']:6.3f} {r['failed']}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print("->", args.csv)


if __name__ == "__main__":
    main()
