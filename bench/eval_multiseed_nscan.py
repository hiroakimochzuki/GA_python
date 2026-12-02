"""Benchmark nscan (300 layouts, truth = mean of RHCR seeds 1-5, N = 10..60) for the
1-seed vs multi-seed label models and their training-seed replicas. Same metrics as
bench/analyze_nscan.py (tau, tau over GA layouts, MAE, bias); no plot.

  python bench/eval_multiseed_nscan.py   -> bench/data/multiseed/nscan_metrics.csv
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from analyze_nscan import truth_table, one_seed_tau  # noqa: E402
from build_benchmark import build_layout_info, str_to_genes  # noqa: E402
from eval_multiseed_holdout import MODELS, S1  # noqa: E402
from eval_surrogate import predict  # noqa: E402
import src.facility as facility  # noqa: E402


def main():
    bench = os.path.join(ROOT, "bench/data/nscan")
    layouts = pd.read_csv(os.path.join(bench, "layouts.csv"), dtype=str)
    meta = json.load(open(os.path.join(bench, "meta.json")))
    fac = facility.load_facilities_from_file(meta["args"]["facilities"])
    flow = facility.load_flow_pair_from_file(meta["args"]["flows"])
    infos = [build_layout_info(fac, flow, str_to_genes(g)) for g in layouts.genes]
    ids = list(layouts.layout_id)
    source = layouts.set_index("layout_id").source
    rows, ptau, P = [], [], {}
    for n in (10, 20, 30, 40, 50, 60):
        per_seed = truth_table(n, ["bench/data/v1", "bench/data/nscan"]).reindex(ids).dropna()
        truth = per_seed.mean(axis=1)
        g = source.reindex(truth.index).values == "G"
        rows.append(dict(model="RHCR_1seed", N=n, n=len(truth), tau=one_seed_tau(per_seed), tau_G=one_seed_tau(per_seed[g])))
        for m in MODELS:
            spec = (m, os.path.join(ROOT, S1), os.path.join(ROOT, f"model/{m}_throughput_predictor.keras"))
            p = pd.Series(predict(spec, ids, infos, os.path.join(bench, "preds"), 1000, n), index=ids).reindex(truth.index)
            P[(m, n)] = p
            rows.append(dict(model=m, N=n, n=len(truth), tau=stats.kendalltau(truth, p).statistic,
                             tau_G=stats.kendalltau(truth[g], p[g]).statistic,
                             mae=float(np.abs(p - truth).mean()), bias=float((p - truth).mean())))
        # how far apart are the predictions of two models (tau between them, all 300 layouts)
        for base in ("mNf_eta_s1N", "mNf_etaS_s1N"):
            for a, b, kind in ((base, base + "_ms5", "labels 1 vs 5 seeds"), (base, base + "_t1", "training seed (1 seed)"),
                               (base + "_ms5", base + "_ms5_t1", "training seed (5 seeds)"),
                               (base + "_t1", base + "_ms5_t1", "labels 1 vs 5 seeds (t1)")):
                if (a, n) in P and (b, n) in P:
                    ptau.append(dict(base=base, a=a, b=b, kind=kind, N=n, tau=stats.kendalltau(P[(a, n)], P[(b, n)]).statistic))
    pd.DataFrame(ptau).to_csv(os.path.join(ROOT, "bench/data/multiseed/pred_tau.csv"), index=False)
    t = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "bench/data/multiseed"), exist_ok=True)
    t.to_csv(os.path.join(ROOT, "bench/data/multiseed/nscan_metrics.csv"), index=False)
    print(t.pivot(index="model", columns="N", values="tau").round(3))


if __name__ == "__main__":
    main()
