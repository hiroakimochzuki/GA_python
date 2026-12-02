"""Metrics for judging a surrogate by how well it orders layouts.

Higher values are better for every quantity passed in (throughput), so
"best" means the largest value. Groups are sets of layouts that the GA would
actually compare with each other (same run, or a parent and its mutants);
pairs are only formed inside a group.
"""

import numpy as np
from scipy import stats


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
    }


def rank_correlations(y_true, y_pred):
    if len(y_true) < 2:
        return {"kendall_tau": float("nan"), "spearman": float("nan")}
    return {
        "kendall_tau": float(stats.kendalltau(y_true, y_pred).statistic),
        "spearman": float(stats.spearmanr(y_true, y_pred).statistic),
    }


def pairwise_accuracy(y_true, y_pred, groups, margin=0.0):
    """Share of within-group pairs whose order the prediction gets right.

    With tournament size 2 this is the chance that a tournament picks the
    truly better of the two layouts. Pairs whose true values differ by no
    more than `margin` are skipped (their order is within the noise); a tie
    in the prediction counts as half right.
    Returns (accuracy, number_of_pairs).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    groups = np.asarray(groups)
    correct = 0.0
    n_pairs = 0
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) < 2:
            continue
        t, p = y_true[idx], y_pred[idx]
        dt = t[:, None] - t[None, :]
        dp = p[:, None] - p[None, :]
        upper = np.triu(np.ones_like(dt, dtype=bool), k=1)
        use = upper & (np.abs(dt) > margin)
        agree = np.sign(dt[use]) == np.sign(dp[use])
        ties = dp[use] == 0
        correct += np.sum(agree & ~ties) + 0.5 * np.sum(ties)
        n_pairs += int(use.sum())
    return (correct / n_pairs if n_pairs else float("nan")), n_pairs


def top_pairwise_accuracy(y_true, y_pred, groups, top_frac=0.25, margin=0.0):
    """pairwise_accuracy over the pairs where both layouts are in the true
    top `top_frac` of their group: the hard comparisons late in a GA run."""
    df = {"t": np.asarray(y_true, dtype=float), "p": np.asarray(y_pred, dtype=float),
          "g": np.asarray(groups)}
    keep = np.zeros(len(df["t"]), dtype=bool)
    for g in np.unique(df["g"]):
        idx = np.flatnonzero(df["g"] == g)
        pct = stats.rankdata(df["t"][idx]) / len(idx)
        keep[idx[pct > 1.0 - top_frac]] = True
    return pairwise_accuracy(df["t"][keep], df["p"][keep], df["g"][keep], margin=margin)


def topk_precision(y_true, y_pred, k):
    """Share of the predicted top k that are in the true top k."""
    k = min(k, len(y_true))
    if k == 0:
        return float("nan")
    top_true = set(np.argsort(-np.asarray(y_true, dtype=float), kind="stable")[:k])
    top_pred = set(np.argsort(-np.asarray(y_pred, dtype=float), kind="stable")[:k])
    return len(top_true & top_pred) / k


def regret_at_1(y_true, y_pred):
    """True value lost by taking the predicted best instead of the true best."""
    y_true = np.asarray(y_true, dtype=float)
    return float(y_true.max() - y_true[int(np.argmax(y_pred))])


def evaluate_predictions(y_true, y_pred, groups, topk=(5, 20), margin=0.0):
    """All metrics for one set of layouts, as a flat dict."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    result = {"n": len(y_true)}
    result.update(regression_metrics(y_true, y_pred))
    result.update(rank_correlations(y_true, y_pred))
    acc, n_pairs = pairwise_accuracy(y_true, y_pred, groups, margin=margin)
    result["pair_acc"] = acc
    result["n_pairs"] = n_pairs
    for k in topk:
        result[f"top{k}_prec"] = topk_precision(y_true, y_pred, k)
    result["regret@1"] = regret_at_1(y_true, y_pred)
    result["regret@1_rel"] = result["regret@1"] / y_true.max() if y_true.max() > 0 else float("nan")
    return result
