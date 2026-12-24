"""Statistics for the separability analysis, based on numpy and pandas.

    auroc          P(score of a positive > score of a negative), ties counted half
    auroc_delong   the same with DeLong's standard error and a normal 95% interval
    length_strata  answer-length deciles, with truncated answers as a separate stratum
    auroc_strata   AUROC over pairs within strata (e.g. length deciles), then pooled
    bootstrap_weights, auroc_strata_boot   paired bootstrap distributions of `auroc_strata`
    paired_p, holm, stars, format_p        the paired test, its correction and formatting
    within_ranks, rank_corr_strata         rank correlation within strata, for a continuous
                                           target, with the same paired bootstrap

Length is controlled by stratification and not by residualization, because its effect is not
linear: answer length saturates at the canvas limit, and a misspecified regression can reverse
the sign of a comparison. Stratification assumes no functional form, at the cost of excluding
strata in which one class has too few items.

AUROC serves as effect size. It is rank-based and hence invariant to monotone transformations,
so signals in different units, e.g. `traj_nll` (log-likelihood) and `commit_nll` (surprise),
are comparable, and 0.5 always corresponds to no separation. For single AUROCs, DeLong's
variance is available in O(n log n) and avoids bootstrapping every signal and task.

Two classifiers are compared by a paired bootstrap. They are scored on the same prompts but in
different length strata, since models answer the same prompt at different lengths, and no
closed-form paired variance applies. Each draw assigns a Poisson(1) weight to every prompt,
shared by all classifiers. Weights do not change the ranking, so each draw is a weighted count
over one sort per stratum.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def midrank(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties sharing their average rank."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    _, start, counts = np.unique(x[order], return_index=True, return_counts=True)
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(start + (counts + 1) / 2, counts)
    return ranks


def _split(score, positive):
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    ok = np.isfinite(score)
    return score[ok & positive], score[ok & ~positive]


def auroc(score, positive) -> float:
    pos, neg = _split(score, positive)
    if not len(pos) or not len(neg):
        return float("nan")
    r = midrank(np.concatenate([pos, neg]))[: len(pos)]
    return float((r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_delong(score, positive) -> tuple[float, float, float]:
    """(auc, lo, hi), the interval normal at 95%. NaNs in `score` are dropped."""
    pos, neg = _split(score, positive)
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    pooled = midrank(np.concatenate([pos, neg]))
    v10 = (pooled[:m] - midrank(pos)) / n           # per positive: share of negatives below
    v01 = 1 - (pooled[m:] - midrank(neg)) / m       # per negative: share of positives above
    auc = float(v10.mean())
    se = float(np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n))
    return auc, auc - 1.96 * se, auc + 1.96 * se


def residualize(y, X) -> np.ndarray:
    """`y` minus its OLS fit on `X` (plus an intercept), NaN where any input is missing.

    `X` may be a DataFrame with categorical columns; they are one-hot encoded with the
    first level dropped.
    """
    y = np.asarray(y, dtype=np.float64)
    X = pd.get_dummies(pd.DataFrame(X), drop_first=True, dtype=float).to_numpy(np.float64)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    out = np.full(len(y), np.nan)
    if ok.sum() <= X.shape[1] + 1:
        return out
    A = np.column_stack([np.ones(ok.sum()), X[ok]])
    beta, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    out[ok] = y[ok] - A @ beta
    return out


#: Stratum of the answers truncated at the canvas limit, whose true length is unknown.
CUT_STRATUM = 99


def length_strata(content_len, cut, n: int = 10) -> np.ndarray:
    """Length deciles of finished answers, and `CUT_STRATUM` for truncated ones.

    The `content_len` of a truncated answer is the canvas width. Ranking it with finished
    answers would add many ties to the top decile.
    """
    content_len = pd.Series(np.asarray(content_len, dtype=np.float64))
    cut = np.asarray(cut, dtype=bool)
    strata = pd.qcut(content_len.where(~cut), n, labels=False, duplicates="drop").to_numpy(copy=True)
    strata[cut] = CUT_STRATUM
    return strata


def auroc_strata(score, positive, strata) -> tuple[float, float, float]:
    """(auc, lo, hi) over pairs of positives and negatives in the same stratum.

    Per-stratum AUROCs are pooled with weights n_pos * n_neg, i.e. by the number of pairs. The
    interval combines the per-stratum DeLong variances. Strata with fewer than two items of
    either class are excluded.
    """
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    strata = np.asarray(strata)
    aucs, weights, variances = [], [], []
    for k in pd.unique(strata[~pd.isna(strata)]):
        m = strata == k
        pos, neg = _split(score[m], positive[m])
        if len(pos) < 2 or len(neg) < 2:
            continue
        auc, lo, _ = auroc_delong(score[m], positive[m])
        aucs.append(auc)
        weights.append(len(pos) * len(neg))
        variances.append(((auc - lo) / 1.96) ** 2)
    if not aucs:
        return float("nan"), float("nan"), float("nan")
    w = np.asarray(weights, dtype=np.float64) / sum(weights)
    auc = float(w @ np.asarray(aucs))
    se = float(np.sqrt(w ** 2 @ np.asarray(variances)))
    return auc, auc - 1.96 * se, auc + 1.96 * se


def bootstrap_weights(n: int, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """[n_boot, n] Poisson(1) weights, one row per bootstrap draw. Paired comparisons must
    share one matrix."""
    return np.random.default_rng(seed).poisson(1.0, size=(n_boot, n)).astype(np.float32)


def auroc_strata_boot(score, positive, strata, weights) -> np.ndarray:
    """[n_boot] `auroc_strata` under each row of `weights` (`bootstrap_weights`).

    Each (positive, negative) pair within a stratum has weight w_pos * w_neg, with ties counted
    half, and strata are pooled by their weighted pair count. With unit weights this equals
    `auroc_strata`. The same strata are excluded (fewer than two items of either class).
    """
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    strata = np.asarray(strata)
    weights = np.asarray(weights)
    if not np.isfinite(score).all():
        raise ValueError("bootstrap AUROC needs a finite score for every item")
    num = np.zeros(len(weights))
    den = np.zeros(len(weights))
    for k in pd.unique(strata[~pd.isna(strata)]):
        idx = np.flatnonzero(strata == k)
        if positive[idx].sum() < 2 or (~positive[idx]).sum() < 2:
            continue
        idx = idx[np.argsort(score[idx], kind="mergesort")]
        # One column per distinct score: total weight of the positives and negatives with it.
        _, start = np.unique(score[idx], return_index=True)
        pos = np.add.reduceat(weights[:, idx] * positive[idx], start, axis=1)
        neg = np.add.reduceat(weights[:, idx] * ~positive[idx], start, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        num += (pos * (below + 0.5 * neg)).sum(1)
        den += pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def paired_p(a, b) -> float:
    """Two-sided p-value for a != b from paired bootstrap draws, using the bootstrap standard
    error of the difference and a normal reference distribution.

    The empirical tail probability has a resolution of only 0.001 with 1,000 draws, which is
    too coarse after Holm correction.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    d = d[np.isfinite(d)]
    se = d.std(ddof=1)
    if se == 0:
        return 1.0 if d.mean() == 0 else 0.0
    return float(math.erfc(abs(d.mean()) / se / math.sqrt(2)))


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def format_p(p: float) -> str:
    """Format a bootstrap p-value; values below 1e-4 are reported as a bound."""
    return "p<0.0001" if p < 1e-4 else f"p={p:.2g}"


def within_ranks(x, strata, min_n: int = 5) -> np.ndarray:
    """Centred percentile rank within each stratum: (rank - 1/2) / n - 1/2, ties averaged.

    Every stratum has mean 0 and the same spread, so correlating two such ranks compares items
    only within their stratum. NaN where `x` is missing or the stratum contains fewer than
    `min_n` values.
    """
    x = pd.Series(np.asarray(x, dtype=np.float64))
    strata = pd.Series(np.asarray(strata)).astype(str)
    ok = x.notna()
    g = x[ok].groupby(strata[ok])
    n = g.transform("count")
    r = (g.rank() - 0.5) / n - 0.5
    out = np.full(len(x), np.nan)
    keep = (n >= min_n).to_numpy()
    out[np.flatnonzero(ok.to_numpy())[keep]] = r.to_numpy()[keep]
    return out


def rank_corr_strata(pred, target, strata, weights=None, min_n: int = 5):
    """Rank correlation of `pred` and `target` within strata.

    Computed as the correlation of `within_ranks` over the items for which both are defined. It
    is the continuous counterpart of `auroc_strata`: 0 means that `pred` does not order items
    within a stratum, regardless of differences between strata. With one stratum and no ties it
    equals Spearman's rho.

    If `weights` ([n_boot, n], `bootstrap_weights`) is given, [n_boot] weighted correlations
    with fixed ranks are returned. Predictors evaluated with the same weights are paired.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    strata = np.asarray(strata)
    ok = np.isfinite(pred) & np.isfinite(target)
    x = np.full(len(pred), np.nan)
    y = np.full(len(pred), np.nan)
    x[ok] = within_ranks(pred[ok], strata[ok], min_n)
    y[ok] = within_ranks(target[ok], strata[ok], min_n)
    use = np.isfinite(x) & np.isfinite(y)
    x, y = x[use], y[use]
    if weights is None:
        den = np.sqrt((x * x).sum() * (y * y).sum())
        return float((x * y).sum() / den) if den > 0 else float("nan")
    w = np.asarray(weights)[:, use]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ (x * y)) / np.sqrt((w @ (x * x)) * (w @ (y * y)))
