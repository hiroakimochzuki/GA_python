"""Build the multi-seed label report: template.html + CSVs of bench/data/multiseed.

  python bench/data/multiseed/report/build_multiseed_report.py [out.html]
"""
import json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.dirname(HERE)
ho = pd.read_csv(os.path.join(D, "holdout_metrics.csv"))
ho = ho[ho.n > 0]
ns = pd.read_csv(os.path.join(D, "nscan_metrics.csv"))
out = {
    "shift": pd.read_csv(os.path.join(D, "label_shift.csv")).round(3).to_dict("records"),
    "noise": pd.read_csv(os.path.join(D, "label_noise.csv")).round(4).to_dict("records"),
    "holdout": ho[["model", "label", "set", "N", "n", "tau", "mae", "bias", "top10_prec"]].round(4).to_dict("records"),
    "nscan": ns.round(4).where(ns.notna(), None).to_dict("records"),
}
pt = os.path.join(D, "pred_tau.csv")
out["pred_tau"] = pd.read_csv(pt).round(4).to_dict("records") if os.path.exists(pt) else []
html = open(os.path.join(HERE, "template.html"), encoding="utf-8").read().replace("__DATA__", json.dumps(out, separators=(",", ":")))
dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "index.html")
open(dst, "w", encoding="utf-8").write(html)
print(dst, len(html))
