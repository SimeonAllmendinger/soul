"""Cross-validate the CNN on `classify.TASKS`, with rows formatted as in `classify`.

Tasks, length strata, scores, folds and the leave-one-source-out rule are taken from
`src/signals/classify.py`. Probe and signal classifiers thus differ only in the model and its
input, `[C, tau, position]` instead of a feature frame.

**Choice of metric.** Answer length alone separates the classes, and by average precision it
outperforms every individual signal on several sources. `auc_within` therefore counts only
pairs inside one length stratum, and `auc_within_source` only pairs that additionally come from
the same corpus.

The input array is normalized for length (`probe.tensors`), so the CNN has no direct access to
it. `T` and `content_len` can still influence the dynamics, which the stratified metrics
control for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.signals import classify

FEATURES = "posterior tensor"


def _fit(X, y, seed, cnn_kw):
    from src.probe.cnn import CNN

    return CNN(seed=seed, **cnn_kw).fit(X, y)


def _proba(model, X, classes):
    p = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in classes]
    return p[:, order]


def cross_validate(df, X, task, *, folds: int = 5, seed: int = 0, **cnn_kw) -> dict:
    """Stratified k-fold over the task's rows, returning the same fields as
    `classify.cross_validate_task`.

    `df` and `X` must be aligned by `probe.data.align`.
    """
    sub, y = task.data(df)
    rows = df.index.get_indexer(sub.index)
    Xt = X[rows]
    strata = sub[classify.STRATUM].to_numpy()
    oof = np.full((len(sub), len(task.classes)), np.nan)
    per_fold = []
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for train, test in cv.split(Xt, y):
        model = _fit(Xt[train], y.iloc[train], seed, cnn_kw)
        oof[test] = _proba(model, Xt[test], task.classes)
        per_fold.append(classify.scores(y.iloc[test], oof[test], task.classes, strata[test]))
    f = pd.DataFrame(per_fold)
    source_strata = sub["corpus"].astype(str).to_numpy() + "|" + strata.astype(str)
    within_source = np.nanmean([
        classify.stats.auroc_strata(oof[:, j], y.to_numpy() == c, source_strata)[0]
        for j, c in enumerate(task.classes)])
    return {"task": task.name, "features": FEATURES, "model": "cnn", "n": len(sub),
            **{k: f[k].mean() for k in f}, **{f"{k}_sd": f[k].std() for k in f},
            "auc_within_source": float(within_source),
            "oof": oof, "y": y.to_numpy(), "index": sub.index.to_numpy(), "strata": strata}


def cross_validate_multilabel(df, X, columns, *, folds: int = 5, seed: int = 0,
                              **cnn_kw) -> dict:
    """One network with a sigmoid output per source, evaluated on every prompt.

    `classify.TASKS` compares a source with the CONTROL prompts only. Here the negatives of each
    output also include the prompts of the other sources. Folds are stratified by the exclusive
    `profile`, since one network serves all outputs. The fold index is returned so that
    thresholds can be fitted out of fold.
    """
    y = df[list(columns)].astype(bool).to_numpy()
    strata = df[classify.STRATUM].to_numpy()
    oof = np.full(y.shape, np.nan)
    fold = np.empty(len(df), dtype=np.int8)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for k, (train, test) in enumerate(cv.split(X, df[classify.PROFILE].to_numpy())):
        model = _fit(X[train], y[train], seed, cnn_kw)
        oof[test] = model.predict_proba(X[test])
        fold[test] = k
    source_strata = df["corpus"].astype(str).to_numpy() + "|" + strata.astype(str)
    return {"columns": list(columns), "oof": oof, "y": y, "fold": fold,
            "index": df.index.to_numpy(), "strata": strata,
            "auc_within_source": [classify.stats.auroc_strata(oof[:, j], y[:, j], source_strata)[0]
                                  for j in range(y.shape[1])],
            "auc_within": [classify.stats.auroc_strata(oof[:, j], y[:, j], strata)[0]
                           for j in range(y.shape[1])],
            "auc": [classify.stats.auroc_strata(oof[:, j], y[:, j], np.zeros(len(df)))[0]
                    for j in range(y.shape[1])]}


def leave_one_source_out(df, X, task, *, min_per_class: int = 30, seed: int = 0,
                         **cnn_kw) -> pd.DataFrame:
    """Train on all other corpora and test on one, as in `classify.leave_one_source_out`."""
    sub, y = task.data(df)
    rows = df.index.get_indexer(sub.index)
    Xt = X[rows]
    strata = sub[classify.STRATUM].to_numpy()
    out = []
    for src in sorted(sub["corpus"].unique()):
        test = (sub["corpus"] == src).to_numpy()
        counts = y[test].value_counts()
        if any(counts.get(c, 0) < min_per_class for c in task.classes):
            continue
        if any(y[~test].value_counts().get(c, 0) < min_per_class for c in task.classes):
            continue
        model = _fit(Xt[~test], y[~test], seed, cnn_kw)
        p = _proba(model, Xt[test], task.classes)
        out.append({"corpus": src, "n": int(test.sum()),
                    **classify.scores(y[test], p, task.classes, strata[test])})
    return pd.DataFrame(out)


def saliency(model, X, klass: int, *, patch=(5, 8), stride=(2, 4)) -> np.ndarray:
    """[GRID, POS]: mean decrease in P(class) when a patch of (tau, position) is occluded.

    The patch is replaced by the per-channel mean of `X`. Zero would not be neutral, because it
    represents a confident, low-entropy prediction on these channels. Overlapping patches are
    averaged.

    Occlusion measures how the prediction changes if a region of the trajectory is
    uninformative.
    """
    X = np.asarray(X, dtype=np.float32)
    base = model.predict_proba(X)[:, klass]
    fill = X.mean(axis=(0, 2, 3))[None, :, None, None]
    _, _, n_t, n_p = X.shape
    drop = np.zeros((n_t, n_p))
    hits = np.zeros((n_t, n_p))
    for t in range(0, max(n_t - patch[0] + 1, 1), stride[0]):
        for p in range(0, max(n_p - patch[1] + 1, 1), stride[1]):
            z = X.copy()
            z[:, :, t:t + patch[0], p:p + patch[1]] = fill
            delta = float((base - model.predict_proba(z)[:, klass]).mean())
            drop[t:t + patch[0], p:p + patch[1]] += delta
            hits[t:t + patch[0], p:p + patch[1]] += 1
    return drop / np.maximum(hits, 1)
