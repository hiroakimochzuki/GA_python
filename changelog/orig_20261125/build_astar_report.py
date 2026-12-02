"""Build the A* GA comparison page: inject bench/data/astar/*.csv / layouts.json into template.html.
Usage: python bench/data/astar/report/build_astar_report.py  -> bench/data/astar/report/index.html"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)
V = ["ASTAR", "RHCR", "mNfesS"]

curve = pd.read_csv(os.path.join(D, "curve.csv"))
final = pd.read_csv(os.path.join(D, "final.csv"))
seeds = pd.read_csv(os.path.join(D, "per_seed.csv"))
layouts = json.load(open(os.path.join(D, "layouts.json")))

data = {"curve": {}, "final": [], "seeds": [], "layouts": {}}
for (n, v), g in curve[curve.variant.isin(V)].groupby(["N", "variant"]):
    g = g.sort_values("generation")
    data["curve"].setdefault(str(n), {})[v] = [
        {"g": int(r.generation), "h": round(r.hours, 4), "t": round(r.true, 4), "lo": round(r.true_min, 4),
         "hi": round(r.true_max, 4), "f": round(r.fitness, 4), "k": int(r.n_ga_seeds)} for r in g.itertuples()]
for r in final[final.variant.isin(V)].itertuples():
    sub = seeds[(seeds.N == r.N) & (seeds.variant == r.variant)]
    data["final"].append({"n": int(r.N), "v": r.variant, "g": int(r.generation), "k": int(r.n_ga_seeds),
                          "t": round(r.true, 4), "min": round(r.true_min, 4), "f": round(r.fitness, 4),
                          "h": round(r.hours, 3), "d": round(sub.d.mean(), 3), "eta": round(sub.eta.mean(), 4),
                          "diff": None if pd.isna(r.diff_vs_sigmoid) or r.variant == "mNfesS" else round(r.diff_vs_sigmoid, 4),
                          "p": None if pd.isna(r.p_vs_sigmoid) else float(f"{r.p_vs_sigmoid:.2g}")})
for r in seeds[seeds.variant.isin(V)].itertuples():
    data["seeds"].append({"n": int(r.N), "v": r.variant, "s": int(r.ga_seed), "t": round(r.true, 4),
                          "f": round(r.fitness, 4), "d": round(r.d, 3), "eta": round(r.eta, 4)})
for k, L in layouts.items():
    n, v = k.split(":")
    if v in V:
        data["layouts"][k] = {kk: L[kk] for kk in ("seed", "true", "fitness", "d", "size", "obstacles", "inducts", "ejects")}

html = open(os.path.join(HERE, "template.html")).read().replace("__DATA__", json.dumps(data, separators=(",", ":")))
open(os.path.join(HERE, "index.html"), "w").write(html)
print(len(html), "bytes ->", os.path.join(HERE, "index.html"))
