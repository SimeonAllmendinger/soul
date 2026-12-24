"""Predict the source labels from the signals, controlling for answer length.

    feature_frame     the signal table and the normalized-time curves as one wide frame
    TASKS             row selection and target: each source of uncertainty against CONTROL,
                      and the five-way task over all of them
    testability       per task, the corpora that contain enough items of every class
    FEATURE_SETS      length only | signals | signals + curves | the last at matched length
    StratumPercentile a transformer: each feature -> a randomized percentile within its
                      length stratum, fitted on the training fold only
    make_model        dummy | logistic regression | gradient-boosted trees | random forest,
                      as a Pipeline
    cross_validate_task, leave_one_source_out, group_importance

**Metric.** Answer length alone separates the sources, with a pooled AUC of 0.57-0.87 across
the tasks. Every evaluation therefore reports `auc_within`, the one-vs-rest AUC over pairs of
items in the same length stratum (`stats.length_strata`). A classifier that uses only length
scores about 0.5 on it.

`auc_within_source` counts only pairs from the same corpus and the same length stratum.
Cross-validation folds mix corpora, so a model can score within length strata by recognising a
corpus whose items all belong to one class; restricting pairs to one corpus excludes this.
These strata are small, which biases estimates below 0.5 in small samples. The metric should
therefore be compared with the length-only baseline and not with 0.5.

Transforming the features does not suffice as a control. Replacing features by their
within-stratum percentile (`StratumPercentile`, the "matched length" set) removes length from
each marginal, but two leaks remained on recorded data. Tied values identified the stratum,
which randomizing ties resolves (see the class). In addition, tree models could recognise the
stratum from the signals jointly (pooled AUC 0.68 against 0.59 within strata). Within-stratum
AUC is affected by neither. The matched set is retained as an additional control.

**Models.** Logistic regression is the linear, interpretable baseline. Histogram gradient
boosting captures thresholds and interactions and handles undefined signals natively. A random
forest captures interactions by averaging decorrelated trees, which tests whether a result is
specific to boosting; it also accepts undefined signals. A dummy classifier that predicts the
class prior defines chance level. Hyperparameters are not tuned, since the aim is to test for
the presence of a signal and not to maximise performance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import catalog, stats

STRATUM = "len_stratum"
LENGTH = ["log_len", "cut"]

#: The sources of uncertainty a prompt can have (paper, Table 1). RARITY is a score, not a
#: label, and is therefore not included.
SOURCES = ("TASK", "CONTEXT", "ALEATORIC", "UNRESOLVED")

#: The classes of the five-way task: the four sources and the prompts without any. The
#: dataset's `profile` column assigns each prompt to exactly one class. The 116 prompts with
#: a rarer combination of labels are MIXED and excluded from all tasks.
LABELS = ("CONTROL", *SOURCES)
PROFILE = "profile"

# --- the frame ----------------------------------------------------------------


def curve_columns(name: str) -> list[str]:
    return [f"{name}_{i:02d}" for i in range(catalog.GRID)]


def feature_frame(signal_set) -> pd.DataFrame:
    """The merged table with the curves as columns, plus length and strata.

    The entropy curve is normalized by its initial value, H(tau)/H(0), because `ent_start`
    already contains the level. `held` and `nll` are not normalized.
    """
    df = signal_set.table.copy()
    ent = signal_set.curves["entropy"]
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = ent / ent[:, :1]
    curves = {"entropy": norm, "held": signal_set.curves["held"], "nll": signal_set.curves["nll"]}
    spread = pd.DataFrame(
        np.hstack([curves[n] for n in catalog.CURVES]),
        columns=[c for n in catalog.CURVES for c in curve_columns(n)], index=df.index)
    df = pd.concat([df, spread], axis=1)
    df["log_len"] = np.log1p(df["content_len"])
    df["cut"] = df["cut"].astype(float)
    df[STRATUM] = stats.length_strata(df["content_len"], df["cut"].astype(bool))
    df["stratum_corpus_len"] = df["corpus"].astype(str) + "|" + df[STRATUM].astype(str)
    return df


def signal_columns(df: pd.DataFrame) -> list[str]:
    """Catalog signals that are defined and vary in this run. `ent_end` is dropped where it
    equals `final_entropy`, which is the case for models without a mask token."""
    cols = [n for n in catalog.SIGNAL_NAMES if df[n].notna().any() and df[n].nunique() > 1]
    if "ent_end" in cols and np.allclose(df["ent_end"], df["final_entropy"], equal_nan=True):
        cols.remove("ent_end")
    return cols


# --- tasks --------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    name: str
    question: str
    select: Callable[[pd.DataFrame], pd.Series]
    target: Callable[[pd.DataFrame], pd.Series]
    classes: tuple[str, ...]

    @property
    def binary(self) -> bool:
        return len(self.classes) == 2

    def data(self, df: pd.DataFrame):
        sub = df[self.select(df)]
        y = pd.Series(np.asarray(self.target(sub)), index=sub.index).astype(str)
        return sub, y


def _vs_control(source: str) -> Task:
    """One source against the prompts without any source ("one vs Control" in the paper)."""
    return Task(f"{source} vs CONTROL", f"is this prompt {source}, or does it carry no source?",
                lambda d: d[PROFILE].isin([source, "CONTROL"]),
                lambda d: d[PROFILE], (source, "CONTROL"))


TASKS: dict[str, Task] = {t.name: t for t in (
    Task("all labels", "which source of uncertainty, if any? (the five-way task)",
         lambda d: d[PROFILE].isin(LABELS), lambda d: d[PROFILE], LABELS),
    *(_vs_control(source) for source in SOURCES),
)}

#: Report order: the five-way task, then the individual sources.
TASK_NAMES = tuple(TASKS)


def testability(df: pd.DataFrame, task: Task, min_per_class: int = 30) -> dict:
    """Corpora with at least `min_per_class` items of every class of `task`.

    With two or more, the task can be tested within a corpus and by leave-one-source-out. With
    one or none, a classifier of the source cannot be distinguished from a classifier of the
    corpus.
    """
    sub, y = task.data(df)
    counts = pd.crosstab(sub["corpus"], y)
    ok = [s for s in counts.index
          if all(counts.loc[s].get(c, 0) >= min_per_class for c in task.classes)]
    verdict = ("across corpora" if len(ok) >= 2 else
               "one corpus only" if len(ok) == 1 else "no corpus holds every class")
    return {"task": task.name, "corpora": ", ".join(ok), "n_corpora": len(ok), "verdict": verdict}


# --- features -----------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSet:
    name: str
    matched: bool                       # transform to percentiles within length strata
    columns: Callable[[pd.DataFrame], list[str]]


def _defined_curves(df):
    """The curve columns defined in this run. For autoregressive models all curve columns are
    null, which gradient boosting cannot bin (the imputer of the logistic regression drops
    such columns)."""
    return [c for n in catalog.CURVES for c in curve_columns(n) if df[c].notna().any()]


FEATURE_SETS: dict[str, FeatureSet] = {f.name: f for f in (
    FeatureSet("length only", False, lambda d: LENGTH),
    FeatureSet("signals", False, signal_columns),
    FeatureSet("signals + curves", False, lambda d: signal_columns(d) + _defined_curves(d)),
    FeatureSet("signals + curves, matched length", True,
               lambda d: signal_columns(d) + _defined_curves(d)),
)}


def design(df: pd.DataFrame, feature_set: FeatureSet) -> pd.DataFrame:
    """The model input: the feature columns, preceded by the stratum for matched sets."""
    cols = feature_set.columns(df)
    return df[([STRATUM] if feature_set.matched else []) + cols]


class StratumPercentile(TransformerMixin, BaseEstimator):
    """Map each feature to a randomized percentile among training rows of the same stratum.

    Expects a DataFrame whose column `stratum` contains the stratum; the column is dropped from
    the output. For strata not seen in training, all training rows are used. NaN is preserved.

    **Randomization.** A mid-percentile, (rank + ties/2) / n, depends on the size and the tie
    pattern of the stratum. On recorded data, 98% of the distinct values of transformed answer
    length occurred in only one stratum, so a tree could infer the stratum, and hence length,
    from the exact value. Length alone then scored a pooled AUC of 0.67 on a task where its
    within-stratum AUC is 0.49. Each value is therefore placed uniformly at random within its
    rank interval: (lo + U * (hi - lo + 1)) / (n + 1), U ~ Uniform(0, 1). All strata then follow
    the same Uniform(0, 1) distribution. The draw is seeded and thus reproducible.
    """

    def __init__(self, stratum: str = STRATUM, seed: int = 0):
        self.stratum = stratum
        self.seed = seed

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.features_ = [c for c in X.columns if c != self.stratum]
        values = X[self.features_].to_numpy(np.float64)
        strata = X[self.stratum].to_numpy()

        def tables(rows):
            return [np.sort(col[np.isfinite(col)]) for col in values[rows].T]

        self.tables_ = {k: tables(strata == k) for k in pd.unique(strata)}
        self.global_ = tables(np.ones(len(X), bool))
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        values = X[self.features_].to_numpy(np.float64)
        strata = X[self.stratum].to_numpy()
        rng = np.random.default_rng(self.seed)
        u = rng.random(values.shape)
        out = np.full(values.shape, np.nan)
        for k in pd.unique(strata):
            rows = np.flatnonzero(strata == k)
            table = self.tables_.get(k, self.global_)
            for j, ref in enumerate(table):
                if not len(ref):
                    ref = self.global_[j]
                v = values[rows, j]
                lo = np.searchsorted(ref, v, "left")
                hi = np.searchsorted(ref, v, "right")
                p = (lo + u[rows, j] * (hi - lo + 1)) / (len(ref) + 1)
                out[rows, j] = np.where(np.isfinite(v), p, np.nan)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.features_, dtype=object)


# --- models -------------------------------------------------------------------

MODELS = ("dummy", "logistic regression", "gradient boosting", "random forest")


def make_model(kind: str, matched: bool, seed: int = 0):
    front = [StratumPercentile(seed=seed)] if matched else []
    if kind == "dummy":
        return make_pipeline(*front, SimpleImputer(strategy="median"),
                             DummyClassifier(strategy="prior"))
    if kind == "logistic regression":
        return make_pipeline(*front, SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    if kind == "gradient boosting":
        return make_pipeline(*front, HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, class_weight="balanced", early_stopping=False,
            random_state=seed))
    if kind == "random forest":
        # A minimum of 20 items per leaf prevents trees from memorising single prompts, and
        # "sqrt" features per split decorrelates them. One thread, since the functions below
        # already run one fit per process.
        return make_pipeline(*front, RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=20,
            class_weight="balanced_subsample", n_jobs=1, random_state=seed))
    raise ValueError(f"unknown model {kind!r}")


# --- evaluation ---------------------------------------------------------------
#
# All fits run on one thread. The OpenMP pool of gradient boosting oversubscribes CPUs with
# mixed core types: 5k rows took 30 s per fold with the default and 4 s on one thread.


def scores(y_true, proba, classes, strata) -> dict:
    """Evaluation metrics for rows aligned with `proba` (columns in the order of `classes`):

    auc_within   one-vs-rest ROC AUC over pairs in the same length stratum, macro-averaged
                 over classes
    auc          the same over all pairs, including differences in length
    balanced_accuracy, f1_macro   of the argmax prediction
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[proba.argmax(1)]
    # Macro one-vs-rest AUC computed directly, because sklearn's multiclass version requires
    # sorted labels. For two classes it equals the ordinary AUC.
    auc = [roc_auc_score(y_true == c, proba[:, j]) for j, c in enumerate(classes)]
    within = [stats.auroc_strata(proba[:, j], y_true == c, strata)[0]
              for j, c in enumerate(classes)]
    return {"auc_within": float(np.nanmean(within)), "auc": float(np.mean(auc)),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "f1_macro": f1_score(y_true, pred, average="macro", labels=list(classes))}


def _proba(model, X, classes):
    """predict_proba with columns in `classes` order."""
    p = model.predict_proba(X)
    order = [list(model.classes_).index(c) for c in classes]
    return p[:, order]


def cross_validate_task(df, task: Task, feature_set: FeatureSet, kind: str,
                        folds: int = 5, seed: int = 0) -> dict:
    """Stratified k-fold on the task's rows.

    Returns the mean and standard deviation of every score over folds, and the out-of-fold
    probabilities (`oof`, rows aligned with `y`/`index`, columns in `task.classes` order).
    """
    sub, y = task.data(df)
    X = design(sub, feature_set)
    strata = sub[STRATUM].to_numpy()
    oof = np.full((len(X), len(task.classes)), np.nan)
    per_fold = []
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    with threadpool_limits(1):
        for train, test in cv.split(X, y):
            model = make_model(kind, feature_set.matched, seed).fit(X.iloc[train], y.iloc[train])
            oof[test] = _proba(model, X.iloc[test], task.classes)
            per_fold.append(scores(y.iloc[test], oof[test], task.classes, strata[test]))
    f = pd.DataFrame(per_fold)
    # Within corpus and length stratum, computed on the pooled out-of-fold scores because the
    # strata are too small per fold. Every corpus occurs in every training fold, so a model
    # could otherwise score within length strata by recognising the corpus.
    source_strata = sub["corpus"].astype(str).to_numpy() + "|" + strata.astype(str)
    within_source = np.nanmean([stats.auroc_strata(oof[:, j], y.to_numpy() == c, source_strata)[0]
                                for j, c in enumerate(task.classes)])
    return {"task": task.name, "features": feature_set.name, "model": kind, "n": len(X),
            **{k: f[k].mean() for k in f}, **{f"{k}_sd": f[k].std() for k in f},
            "auc_within_source": float(within_source),
            "oof": oof, "y": y.to_numpy(), "index": sub.index.to_numpy(), "strata": strata}


def leave_one_source_out(df, task: Task, feature_set: FeatureSet, kind: str,
                         min_per_class: int = 30, seed: int = 0) -> pd.DataFrame:
    """Train on all other corpora and test on one, to measure transfer across corpora.

    Only corpora with at least `min_per_class` items of every class are tested. The others
    (e.g. SimpleQA, which contains no source) are used for training only. Each row contains the
    held-out predictions (`proba`, columns in `task.classes` order, with row-aligned `y`,
    `index` and `strata`), so that classifiers can be compared per item.
    """
    sub, y = task.data(df)
    X = design(sub, feature_set)
    strata = sub[STRATUM].to_numpy()
    rows = []
    with threadpool_limits(1):
        for src in sorted(sub["corpus"].unique()):
            test = (sub["corpus"] == src).to_numpy()
            counts = y[test].value_counts()
            if any(counts.get(c, 0) < min_per_class for c in task.classes):
                continue
            model = make_model(kind, feature_set.matched, seed).fit(X[~test], y[~test])
            p = _proba(model, X[test], task.classes)
            rows.append({"corpus": src, "n": int(test.sum()),
                         **scores(y[test], p, task.classes, strata[test]),
                         "proba": p, "y": y[test].to_numpy(), "index": sub.index[test].to_numpy(),
                         "strata": strata[test]})
    return pd.DataFrame(rows)


def feature_groups(columns) -> dict[str, list[str]]:
    """Assign every column to a group: the catalog families, one per curve, and length."""
    family = {s.name: s.family for s in catalog.CATALOG}
    groups: dict[str, list[str]] = {}
    for c in columns:
        if c == STRATUM:
            continue
        if c in family:
            g = family[c]
        elif c in LENGTH:
            g = "length"
        else:
            g = f"curve: {c.rsplit('_', 1)[0]}"
        groups.setdefault(g, []).append(c)
    return groups


def group_importance(df, task: Task, feature_set: FeatureSet, kind: str,
                     folds: int = 5, repeats: int = 3, seed: int = 0) -> pd.DataFrame:
    """Decrease in held-out within-stratum AUC when one feature group is permuted.

    The columns of a group are permuted jointly, so that correlated signals within it cannot
    compensate for each other, and only within length strata, so that the association with
    length is preserved. Mean and standard deviation over folds x repeats.
    """
    sub, y = task.data(df)
    X = design(sub, feature_set)
    strata = sub[STRATUM].to_numpy()
    groups = feature_groups(X.columns)
    rng = np.random.default_rng(seed)
    drops = {g: [] for g in groups}
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    with threadpool_limits(1):
        for train, test in cv.split(X, y):
            model = make_model(kind, feature_set.matched, seed).fit(X.iloc[train], y.iloc[train])
            Xt, yt, st = X.iloc[test], y.iloc[test], strata[test]
            base = scores(yt, _proba(model, Xt, task.classes), task.classes, st)["auc_within"]
            for g, cols in groups.items():
                for _ in range(repeats):
                    order = np.arange(len(Xt))
                    for k in np.unique(st):
                        idx = np.flatnonzero(st == k)
                        order[idx] = rng.permutation(idx)
                    Xp = Xt.copy()
                    Xp[cols] = Xt[cols].to_numpy()[order]
                    got = scores(yt, _proba(model, Xp, task.classes), task.classes, st)
                    drops[g].append(base - got["auc_within"])
    return (pd.DataFrame({"group": g, "auc_within_drop": np.mean(v), "sd": np.std(v),
                          "n_features": len(groups[g])} for g, v in drops.items())
            .sort_values("auc_within_drop", ascending=False, ignore_index=True))


def run_grid(df, tasks=None, feature_sets=None, models=MODELS, folds: int = 5,
             seed: int = 0, n_jobs: int = -1) -> list[dict]:
    """`cross_validate_task` for every (task, feature set, model), one process each.

    The dummy ignores its features and therefore runs once per task, on "length only".
    """
    from joblib import Parallel, delayed

    tasks = list(TASKS.values()) if tasks is None else [TASKS[t] for t in tasks]
    feature_sets = (list(FEATURE_SETS.values()) if feature_sets is None
                    else [FEATURE_SETS[f] for f in feature_sets])
    jobs = [(t, f, m) for t in tasks for f in feature_sets for m in models
            if m != "dummy" or f.name == "length only"]
    return Parallel(n_jobs=n_jobs)(
        delayed(cross_validate_task)(df, t, f, m, folds, seed) for t, f, m in jobs)
