"""The few statistics the separability question needs, in numpy alone.

    auroc          P(score of a positive > score of a negative), ties counted half
    auroc_delong   the same with DeLong's standard error and a normal 95% interval
    length_strata  answer-length deciles, with canvas-cut answers as a stratum of their own
    auroc_strata   AUROC compared only within strata (e.g. length deciles), then pooled
    bootstrap_weights, auroc_strata_boot   paired bootstrap distributions of `auroc_strata`
    paired_p, holm, stars, format_p        the test between two of them, corrected and printed
    within_ranks, rank_corr_strata         rank correlation inside strata, for a continuous
                                           target, with the same paired bootstrap

Stratifying rather than residualizing, because the confound is not linear: answer length
saturates at the canvas cap, and a misfit line can push a signal past zero and flip the
sign of a comparison. A stratified comparison assumes nothing about the form, only compares
like with like, and pays in the strata where one class has too few items.

AUROC is the effect size here because it is rank-based -- invariant to any monotone
rescaling of a signal, so `traj_nll` (log-likelihood) and `commit_nll` (surprise) are on
one scale of separability -- and because 0.5 means "no signature" regardless of units.
DeLong rather than a bootstrap for one AUROC: exact to O(n log n), and a table of 25
signals times five tasks would otherwise be tens of thousands of re-rankings.

Comparing two *classifiers* is the exception. They are scored on the same prompts, but each
within its own length strata (two models answer the same prompt at different lengths), so no
closed-form paired variance applies. The bootstrap is Poisson: each draw gives every prompt a
Poisson(1) weight, the same weight for every classifier, so each draw is paired by
construction and each classifier keeps its own strata. A weight changes no ranking, so every
draw is a weighted count over one sort per stratum rather than a re-ranking.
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


#: The stratum of answers the canvas cut off. Their length is a floor, not a length.
CUT_STRATUM = 99


def length_strata(content_len, cut, n: int = 10) -> np.ndarray:
    """Deciles of the answers that finished, plus `CUT_STRATUM` for those that did not.

    A cut answer's `content_len` is the canvas width, so ranking it with finished answers
    would put hundreds of ties in the top decile and call them the same length.
    """
    content_len = pd.Series(np.asarray(content_len, dtype=np.float64))
    cut = np.asarray(cut, dtype=bool)
    strata = pd.qcut(content_len.where(~cut), n, labels=False, duplicates="drop").to_numpy(copy=True)
    strata[cut] = CUT_STRATUM
    return strata


def auroc_strata(score, positive, strata) -> tuple[float, float, float]:
    """(auc, lo, hi) with positives compared only against negatives in the same stratum.

    The per-stratum AUROCs are pooled with weights n_pos * n_neg -- the number of pairs
    each contributes -- so this is the AUROC over within-stratum pairs only. A stratum
    missing either class contributes nothing. The interval combines the per-stratum DeLong
    variances; strata with fewer than two of either class are dropped.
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
    """[n_boot, n] Poisson(1) resampling weights, one row per bootstrap draw. Share one
    matrix between everything that must be compared draw by draw."""
    return np.random.default_rng(seed).poisson(1.0, size=(n_boot, n)).astype(np.float32)


def auroc_strata_boot(score, positive, strata, weights) -> np.ndarray:
    """[n_boot] `auroc_strata` under each row of `weights` (`bootstrap_weights`).

    The weighted AUROC counts every (positive, negative) pair inside a stratum with weight
    w_pos * w_neg, ties half, and pools strata by their weighted pair count -- which is what
    `auroc_strata` computes when every weight is 1. Strata `auroc_strata` drops (fewer than two
    of either class) are dropped here too, so the two agree on what is being estimated.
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
        # One column per distinct score: the weight of the positives and negatives sharing it.
        _, start = np.unique(score[idx], return_index=True)
        pos = np.add.reduceat(weights[:, idx] * positive[idx], start, axis=1)
        neg = np.add.reduceat(weights[:, idx] * ~positive[idx], start, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        num += (pos * (below + 0.5 * neg)).sum(1)
        den += pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def paired_p(a, b) -> float:
    """Two-sided p-value for a != b from paired bootstrap draws, by the bootstrap standard
    error of the difference and a normal reference.

    Not the empirical tail share: with 1,000 draws that cannot go below 0.001, and after a
    Holm correction over five tests every clear difference would read p = 0.005 alike.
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
    """A bootstrap p-value to the precision it has: below 1e-4 the normal tail says nothing."""
    return "p<0.0001" if p < 1e-4 else f"p={p:.2g}"


def within_ranks(x, strata, min_n: int = 5) -> np.ndarray:
    """Centred percentile rank inside each stratum: (rank - 1/2) / n - 1/2, ties averaged.

    Every stratum then has mean 0 and the same spread, so a correlation of two such ranks
    compares items only against items of their own stratum. NaN where `x` is missing or the
    stratum holds fewer than `min_n` values.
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
    """Rank correlation of `pred` and `target` counting only within-stratum differences.

    Both sides become `within_ranks` over the items where both exist, and the correlation of
    those centred ranks is taken: 0 means `pred` orders items inside a stratum no better than
    chance, whatever it does across strata -- the continuous counterpart of `auroc_strata`.
    With one stratum and no ties it is Spearman's rho.

    `weights` ([n_boot, n], `bootstrap_weights`) returns [n_boot] correlations with the ranks
    held fixed and every sum reweighted, so two predictors on the same weights are paired.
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
