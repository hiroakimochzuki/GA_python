"""Per-layout truth and predictions of the 1/3/5-seed label models, for the
scatter and error-distribution plots of the multi-seed report.

Rows: (dataset, N, layout). dataset = nscan (292 layouts, N 10-60), ga_train:GA
(392) and trainset:D (1002) holdout layouts (N 10/30/50). Columns: truth (mean of
RHCR seeds 1-5), seed1, mean2_5, and one column per model (cached predictions of
bench/eval_surrogate.predict).

  python bench/export_multiseed_preds.py  -> bench/data/multiseed/preds_long.csv
"""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from analyze_nscan import truth_table  # noqa: E402
from build_benchmark import build_layout_info, layout_info_of, str_to_genes  # noqa: E402
from eval_multiseed_holdout import HOLDOUT, S1  # noqa: E402
from eval_surrogate import predict  # noqa: E402
import src.facility as facility  # noqa: E402

MODELS = ["mNf_eta_s1N", "mNf_eta_s1N_ms3", "mNf_eta_s1N_ms5", "mNf_etaS_s1N", "mNf_etaS_s1N_ms3", "mNf_etaS_s1N_ms5"]


def preds_for(ids, infos, cache, n):
    return {m: predict((m, os.path.join(ROOT, S1), os.path.join(ROOT, f"model/{m}_throughput_predictor.keras")),
                       ids, infos, cache, 1000, n) for m in MODELS}


def main():
    fac = facility.load_facilities_from_file(os.path.join(ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(ROOT, "dataset/flows_2_3.yaml"))
    frames = []
    # benchmark nscan
    bench = os.path.join(ROOT, "bench/data/nscan")
    L = pd.read_csv(os.path.join(bench, "layouts.csv"), dtype=str)
    infos = [build_layout_info(fac, flow, str_to_genes(g)) for g in L.genes]
    ids = list(L.layout_id)
    src = L.set_index("layout_id").source
    for n in (10, 20, 30, 40, 50, 60):
        ps = truth_table(n, ["bench/data/v1", "bench/data/nscan"]).reindex(ids)
        P = preds_for(ids, infos, os.path.join(bench, "preds"), n)
        df = pd.DataFrame({"dataset": "nscan", "N": n, "layout_id": ids, "source": src.reindex(ids).values,
                           "truth": ps[[1, 2, 3, 4, 5]].mean(1, skipna=False).values, "seed1": ps[1].values,
                           "mean2_5": ps[[2, 3, 4, 5]].mean(1, skipna=False).values, **P})
        frames.append(df.dropna(subset=["truth"]))
    # training holdout
    for name in ("ga_train", "trainset"):
        d = os.path.join(ROOT, "bench/data", name)
        meta = json.load(open(os.path.join(d, "meta.json")))
        r = pd.read_csv(os.path.join(d, "results.csv"))
        r = r[(r.target_step == 1000) & (r.status == "ok") & r.rhcr_seed.between(1, 5)].drop_duplicates(["layout_id", "num_agents", "rhcr_seed"])
        T = r.pivot_table(index=["layout_id", "num_agents"], columns="rhcr_seed", values="throughput")
        L = pd.read_csv(os.path.join(d, "layouts.csv"))
        L = L[L.group_id.astype(str).str.contains(HOLDOUT, regex=True)]
        sub = np.where(L.group_id.str.contains("D_val"), "D", "GA")
        info = {row.layout_id: layout_info_of(row._asdict(), fac, flow, meta) for row in L.itertuples(index=False)}
        ids = [i for i in L.layout_id if info[i] is not None]
        subs = pd.Series(sub, index=L.layout_id).reindex(ids)
        for n in (10, 30, 50):
            lab = T.xs(n, level=1).reindex(ids)
            P = preds_for(ids, [info[i] for i in ids], os.path.join(d, "preds"), n)
            df = pd.DataFrame({"dataset": [f"{name}:{s}" for s in subs], "N": n, "layout_id": ids, "source": subs.values,
                               "truth": lab[[1, 2, 3, 4, 5]].mean(1, skipna=False).values, "seed1": lab[1].values,
                               "mean2_5": lab[[2, 3, 4, 5]].mean(1, skipna=False).values, **P})
            frames.append(df.dropna(subset=["truth"]))
    out = pd.concat(frames)
    out.to_csv(os.path.join(ROOT, "bench/data/multiseed/preds_long.csv"), index=False)
    print(out.groupby(["dataset", "N"]).size().to_string())


if __name__ == "__main__":
    main()
