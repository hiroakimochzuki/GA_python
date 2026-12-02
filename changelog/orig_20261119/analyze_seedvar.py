"""RHCR seed variance of one layout, as a function of the simulated steps.

Reads bench/data/seedvar/a<N>/results.csv (bench/build_benchmark.py evaluate
with --target_step 10000 and checkpoints; one row per (layout, seed, step),
completed_tasks = tasks finished by that step). Writes to bench/data/seedvar/:

  curve.csv      per (N, layout, T): mean / sd / cv / quantiles over seeds of
                 the throughput tasks(T)/T
  window.csv     per (N, layout, window of 500 steps): mean / sd over seeds of
                 the throughput inside the window (warm-up, stationarity)
  error.csv      per (N, layout, T, k): error of the mean of k seeds at T steps
                 against the reference (rmse, p95 of |error|, relative to ref)
  rank.csv       per (N, pair of layouts, T, k): P(the k-seed, T-step means
                 order the pair as the references do)
  collapse.csv   per (N, layout, seed): runs whose late throughput collapsed
  reference.csv  per (N, layout): reference throughputs

Reference ("the layout's own throughput"): mean over the held-out seeds of the
throughput over steps 1000-10000 (warm-up excluded). Errors use random subsets
of k seeds; the reference of each draw is computed from the other seeds only.
"""
import argparse, glob, itertools, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = [50, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000]
KS = [1, 2, 3, 5, 10, 20, 50]
WARM = 1000
WIN = 500


def load(d):
    r = pd.read_csv(os.path.join(d, "results.csv"))
    r = r[r.sim_time == 10000]
    tab = {}
    status = {}
    for (lid, s), g in r.groupby(["layout_id", "rhcr_seed"]):
        status[(lid, s)] = g.status.iloc[0]
        if (g.status == "ok").all():
            tab[(lid, s)] = g.set_index("target_step").completed_tasks.astype(float)
    return tab, status, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "bench/data/seedvar"))
    ap.add_argument("--draws", type=int, default=4000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    curve, window, error, rank, coll, refs, walls = [], [], [], [], [], [], []
    for d in sorted(glob.glob(os.path.join(args.dir, "a*"))):
        if not os.path.exists(os.path.join(d, "results.csv")):
            continue
        n = int(os.path.basename(d)[1:])
        tab, status, raw = load(d)
        layouts = list(pd.read_csv(os.path.join(d, "layouts.csv")).layout_id)
        mats = {}
        for lid in layouts:
            seeds = sorted(s for (l, s) in tab if l == lid)
            if len(seeds) < 2:
                continue
            steps = sorted(tab[(lid, seeds[0])].index)
            m = np.array([[tab[(lid, s)][t] for t in steps] for s in seeds])  # tasks by step
            steps = np.array(steps)
            mats[lid] = (seeds, steps, m)
            nfail = sum(1 for (l, s), st in status.items() if l == lid and st != "ok")
            w = raw[(raw.layout_id == lid) & (raw.target_step == 10000)].wall_seconds
            walls.append(dict(N=n, layout=lid, n_seeds=len(seeds), n_failed=nfail,
                              wall_mean=w.mean(), wall_max=w.max()))
            tp = m / steps
            for j, t in enumerate(steps):
                x = tp[:, j]
                curve.append(dict(N=n, layout=lid, T=t, n=len(x), mean=x.mean(), sd=x.std(ddof=1),
                                  cv=x.std(ddof=1) / x.mean() if x.mean() > 0 else np.nan, median=np.median(x),
                                  min=x.min(), p05=np.quantile(x, .05), p95=np.quantile(x, .95), max=x.max()))
            idx = {t: j for j, t in enumerate(steps)}
            for a in range(0, 10000, WIN):
                lo = m[:, idx[a]] if a else 0
                x = (m[:, idx[a + WIN]] - lo) / WIN
                window.append(dict(N=n, layout=lid, start=a, end=a + WIN, mean=x.mean(), sd=x.std(ddof=1),
                                   min=x.min(), max=x.max()))
            ss = (m[:, idx[10000]] - m[:, idx[WARM]]) / (10000 - WARM)    # per-seed steady rate
            med = np.median(ss)
            late = (m[:, idx[10000]] - m[:, idx[9500]]) / 500
            for s, v, lt in zip(seeds, ss, late):
                if lt < 0.5 * med or v < 0.8 * med:
                    # first window whose rate falls under half the median rate
                    wr = np.diff(np.concatenate([[0], m[seeds.index(s), [idx[a] for a in range(WIN, 10001, WIN)]]])) / WIN
                    first = next((a for a, r_ in zip(range(0, 10000, WIN), wr) if r_ < 0.5 * med), None)
                    coll.append(dict(N=n, layout=lid, seed=s, steady=v, late=lt, median_steady=med,
                                     first_low_window=first, tp1000=tp[seeds.index(s), idx[1000]],
                                     tp10000=tp[seeds.index(s), idx[10000]]))
            refs.append(dict(N=n, layout=lid, n=len(seeds), ref_steady=ss.mean(), sd_steady=ss.std(ddof=1),
                             ref_tp10000=tp[:, idx[10000]].mean(), ref_tp1000=tp[:, idx[1000]].mean(),
                             median_steady=med))
        # error of k-seed means (reference from held-out seeds)
        for lid, (seeds, steps, m) in mats.items():
            idx = {t: j for j, t in enumerate(steps)}
            S = len(seeds)
            ss = (m[:, idx[10000]] - m[:, idx[WARM]]) / (10000 - WARM)
            for k in KS:
                if S - k < 10:
                    continue
                picks = np.array([rng.permutation(S) for _ in range(args.draws)])
                sub, rest = picks[:, :k], picks[:, k:]
                ref = ss[rest].mean(1)
                for t in TS:
                    est = (m[:, idx[t]] / t)[sub].mean(1)
                    e = est - ref
                    rel = e / ref
                    error.append(dict(N=n, layout=lid, T=t, k=k, cost_steps=k * t, bias=e.mean(),
                                      rmse=np.sqrt((e ** 2).mean()), p95_abs=np.quantile(np.abs(e), .95),
                                      rel_rmse=np.sqrt((rel ** 2).mean()), rel_p95=np.quantile(np.abs(rel), .95),
                                      rel_bias=rel.mean()))
        # ranking of layout pairs
        for a_, b_ in itertools.combinations(list(mats), 2):
            sa, st, ma = mats[a_]
            sb, _, mb = mats[b_]
            common = sorted(set(sa) & set(sb))
            ia = [sa.index(s) for s in common]
            ib = [sb.index(s) for s in common]
            idx = {t: j for j, t in enumerate(st)}
            ma, mb = ma[ia], mb[ib]
            S = len(common)
            ssa = (ma[:, idx[10000]] - ma[:, idx[WARM]]) / (10000 - WARM)
            ssb = (mb[:, idx[10000]] - mb[:, idx[WARM]]) / (10000 - WARM)
            diff = ssa.mean() - ssb.mean()
            se = np.sqrt(ssa.var(ddof=1) / S + ssb.var(ddof=1) / S)
            for k in KS:
                if k > S:
                    continue
                for paired in (True, False):
                    pa = np.array([rng.permutation(S)[:k] for _ in range(args.draws)])
                    pb = pa if paired else np.array([rng.permutation(S)[:k] for _ in range(args.draws)])
                    for t in TS:
                        ea = (ma[:, idx[t]] / t)[pa].mean(1)
                        eb = (mb[:, idx[t]] / t)[pb].mean(1)
                        p = np.mean(np.sign(ea - eb) == np.sign(diff))
                        rank.append(dict(N=n, a=a_, b=b_, ref_diff=diff, ref_diff_se=se, paired=paired, k=k,
                                         T=t, p_correct=p))
    out = args.dir
    pd.DataFrame(curve).to_csv(os.path.join(out, "curve.csv"), index=False)
    pd.DataFrame(window).to_csv(os.path.join(out, "window.csv"), index=False)
    pd.DataFrame(error).to_csv(os.path.join(out, "error.csv"), index=False)
    pd.DataFrame(rank).to_csv(os.path.join(out, "rank.csv"), index=False)
    pd.DataFrame(coll).to_csv(os.path.join(out, "collapse.csv"), index=False)
    pd.DataFrame(refs).merge(pd.DataFrame(walls), on=["N", "layout"]).to_csv(os.path.join(out, "reference.csv"), index=False)
    print(pd.DataFrame(refs).merge(pd.DataFrame(walls), on=["N", "layout"]).round(4).to_string())
    print("collapsed runs:", len(coll))


if __name__ == "__main__":
    main()
