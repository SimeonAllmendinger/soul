"""Cross-validate the CNN on `classify.TASKS`, returning rows shaped like `classify`'s.

Every scoring decision here is deferred to `src/signals/classify.py`: the tasks, the length
strata, `scores` (so the headline stays within-stratum AUC), the fold scheme and the
leave-one-source-out rule. The only thing this module changes is what the model reads --
`[C, tau, position]` instead of a feature frame. That is what makes the comparison legible:
a CNN row and a gradient-boosting row differ in the model and its input, and in nothing
about how they were measured.

**Why within-stratum AUC and not average precision.** Answer length separates these classes
on its own, strongly: on the recorded run, length alone outscores all 25 hand-designed
signals on several sources by average precision. A metric that lets length count would rank
a length detector first and call it a result. `auc_within` counts only pairs inside a length
stratum, where length is no longer there to read; `auc_within_source` additionally counts
only pairs from the same corpus. Read those two, in that order.

The array itself is already length-normalized (`probe.tensors`), so the CNN has no direct
route to length -- but `T` and `content_len` shape the *dynamics* too, and the stratified
metric is what settles whether anything survives them.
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
    """Stratified k-fold over the task's rows. Same return shape as
    `classify.cross_validate_task`, so results concatenate into one table.

    `df` and `X` must already be aligned by `probe.data.align`.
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
    """One network with a sigmoid per source, scored on every prompt.

    `classify.TASKS` separates a source from the CONTROL prompts, so a prompt carrying a
    different source never enters the comparison. Here every prompt does, and the other sources
    sit among a head's negatives. The folds are stratified on the exclusive `profile` rather than on one
    head, because a single network serves all of them, and the fold index is returned so that a
    later threshold can be fitted out of fold.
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
    """Train on every other corpus, test on one. `classify.leave_one_source_out`'s rule."""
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


def first_layer(df, X, task, *, seed: int = 0, **cnn_kw) -> dict:
    """The CNN's first-layer filters, fitted on every row of `task`, as numpy.

    The first layer is the only one that reads the channels directly, so it is the one whose
    filters can be drawn. Each is folded with its batch norm into what it computes on the
    standardized input, `w * x + b`, so filters are comparable in scale:

        weight     [F, C, 3, 3]   rows along tau, columns along position
        bias       [F]
        constant   [C]            channels with no spread in `X` (Gemma 4's held and flip):
                                  standardized to zero, so their weights are never used
        response   [F, len(PROFILES)]  how strongly the filter fires on each flag profile,
                                  as its mean ReLU output minus that of `none`, in sd across items

    torch stays inside this call, so a caller can run it in a worker process.
    """
    import torch

    from src.probe.cnn import CNN

    sub, y = task.data(df)
    model = CNN(seed=seed, **cnn_kw).fit(X[df.index.get_indexer(sub.index)], y)
    conv, bn = model._net[0], model._net[1]
    scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().numpy()
    weight = conv.weight.detach().numpy() * scale[:, None, None, None]
    bias = (conv.bias - bn.running_mean).detach().numpy() * scale + bn.bias.detach().numpy()

    keep = df["flag_profile"].isin(classify.PROFILES).to_numpy()
    z = torch.from_numpy((X[keep] - model._mu) / model._sd)
    with torch.no_grad():
        act = torch.cat([model._net[:3](z[i:i + 1024]).mean(dim=(2, 3)) for i in range(0, len(z), 1024)]).numpy()
    profile = df["flag_profile"].to_numpy()[keep]
    means = np.stack([act[profile == p].mean(0) for p in classify.PROFILES], axis=1)
    response = (means - means[:, :1]) / (act.std(0)[:, None] + 1e-9)
    return {"weight": weight, "bias": bias, "constant": X.std(axis=(0, 2, 3)) < 1e-6,
            "response": response}


def saliency(model, X, klass: int, *, patch=(5, 8), stride=(2, 4)) -> np.ndarray:
    """[GRID, POS]: mean fall in P(class) when a patch of (tau, position) is flattened.

    The patch is replaced by the per-channel mean of `X`, so the region becomes featureless
    rather than zero -- on these channels zero is a confident, low-entropy *reading*, which
    would be an intervention rather than an ablation. Overlapping patches are averaged, so
    the map is smooth at the stride.

    Occlusion rather than a gradient because it answers the question a reader actually asks:
    if this part of the trajectory were unremarkable, would the probe still fire?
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
