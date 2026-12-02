"""Stage 2 models trained on 1-seed vs multi-seed labels, on the training holdout.

Holdout = layouts of bench/data/ga_train and bench/data/trainset whose group_id
matches train_stage2_multiN.py's --holdout (never trained on). Every model is
scored against the same labels: RHCR seed 1 only, mean of seeds 1-3, mean of
seeds 1-5 (1000 steps, failed runs left out). Also reports how noisy the
training labels were (spread of the 5 seeds per (layout, N)).

  holdout_metrics.csv  per (model, label, set, N): kendall tau, spearman, MAE, bias,
                       top-10% precision, plus RHCR_seed1 (seed 1 as the predictor
                       of the seed 2-5 mean) as a noise ceiling
  label_noise.csv      per (set, N): spread of the 5 seed throughputs

  python bench/eval_multiseed_holdout.py
"""
import json, os, re, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from build_benchmark import layout_info_of  # noqa: E402
from eval_surrogate import predict  # noqa: E402
import src.facility as facility  # noqa: E402

HOLDOUT = r"gadata_s(19|20)$|^D_val$"
S1 = "model/s1N_heatmap_predictor.keras"
MODELS = ["mNf_eta_s1N", "mNf_eta_s1N_ms3", "mNf_eta_s1N_ms5", "mNf_etaS_s1N", "mNf_etaS_s1N_ms3", "mNf_etaS_s1N_ms5",
          # training seed 1 replicas (bench/run_trainseed_check.sh); skipped while missing
          "mNf_eta_s1N_t1", "mNf_etaS_s1N_t1", "mNf_eta_s1N_ms5_t1", "mNf_etaS_s1N_ms5_t1"]
MODELS = [m for m in MODELS if os.path.exists(os.path.join(ROOT, f"model/{m}_throughput_predictor.keras"))]
LABELS = {"seed1": [1], "mean1-3": [1, 2, 3], "mean1-5": [1, 2, 3, 4, 5]}
OUT = os.path.join(ROOT, "bench/data/multiseed")


def main():
    os.makedirs(OUT, exist_ok=True)
    fac = facility.load_facilities_from_file(os.path.join(ROOT, "dataset/facilities_2_3.yaml"))
    flow = facility.load_flow_pair_from_file(os.path.join(ROOT, "dataset/flows_2_3.yaml"))
    rows, noise = [], []
    for name in ("ga_train", "trainset"):
        d = os.path.join(ROOT, "bench/data", name)
        meta = json.load(open(os.path.join(d, "meta.json")))
        r = pd.read_csv(os.path.join(d, "results.csv"))
        r = r[(r.target_step == 1000) & (r.status == "ok") & r.rhcr_seed.between(1, 5)]
        r = r.drop_duplicates(["layout_id", "num_agents", "rhcr_seed"])
        T = r.pivot_table(index=["layout_id", "num_agents"], columns="rhcr_seed", values="throughput")
        # label noise over all layouts with 5 seeds
        full = T.dropna()
        for n, g in full.groupby(level=1):
            v = g.values
            mu = v.mean(1)
            rel = np.abs(v[:, 0] - mu) / np.maximum(mu, 1e-9)
            low = (v < 0.5 * np.median(v, 1, keepdims=True)).any(1)
            noise.append(dict(set=name, N=n, layouts=len(v), mean=mu.mean(), sd_median=np.median(v.std(1, ddof=1)),
                              cv_median=np.median(v.std(1, ddof=1) / np.maximum(mu, 1e-9)),
                              seed1_off_5pct=np.mean(rel > 0.05), seed1_off_10pct=np.mean(rel > 0.10),
                              any_seed_half=np.mean(low)))
        L = pd.read_csv(os.path.join(d, "layouts.csv"))
        L = L[L.group_id.astype(str).str.contains(HOLDOUT, regex=True)]
        L["set"] = np.where(L.group_id.str.contains("D_val"), "D", "GA")
        infos = {row.layout_id: layout_info_of(row._asdict(), fac, flow, meta) for row in L.itertuples(index=False)}
        ids = [i for i in L.layout_id if infos[i] is not None]
        sets = L.set_index("layout_id").set
        for n in (10, 30, 50):
            lab = T.xs(n, level=1).reindex(ids)
            preds = {m: pd.Series(predict((m, os.path.join(ROOT, S1), os.path.join(ROOT, f"model/{m}_throughput_predictor.keras")),
                                          ids, [infos[i] for i in ids], os.path.join(d, "preds"), 1000, n), index=ids)
                     for m in MODELS}
            preds["RHCR_seed1"] = lab[1]
            for sub in ("D", "GA"):
                sid = [i for i in ids if sets[i] == sub]
                for ln, seeds in LABELS.items():
                    y = lab.loc[sid, seeds].mean(1)
                    if ln == "seed1":
                        pass
                    for m, p in preds.items():
                        yy = lab.loc[sid, [2, 3, 4, 5]].mean(1) if m == "RHCR_seed1" else y
                        ok = yy.notna() & p.loc[sid].notna()
                        a, b = p.loc[sid][ok].values, yy[ok].values
                        k = max(1, int(round(0.1 * len(b))))
                        top_true, top_pred = set(np.argsort(-b)[:k]), set(np.argsort(-a)[:k])
                        rows.append(dict(model=m, label=ln if m != "RHCR_seed1" else "mean2-5", set=f"{name}:{sub}", N=n,
                                         n=int(ok.sum()), tau=stats.kendalltau(a, b)[0], spearman=stats.spearmanr(a, b)[0],
                                         mae=np.mean(np.abs(a - b)), bias=np.mean(a - b),
                                         top10_prec=len(top_true & top_pred) / k))
    M = pd.DataFrame(rows).drop_duplicates(["model", "label", "set", "N"])
    M.to_csv(os.path.join(OUT, "holdout_metrics.csv"), index=False)
    pd.DataFrame(noise).to_csv(os.path.join(OUT, "label_noise.csv"), index=False)
    print(pd.DataFrame(noise).round(4).to_string())
    for st in sorted(M.set.unique()):
        print("==", st)
        print(M[(M.set == st) & (M.label == "mean1-5") | (M.set == st) & (M.model == "RHCR_seed1")]
              .pivot(index="model", columns="N", values="tau").round(3))


if __name__ == "__main__":
    main()
