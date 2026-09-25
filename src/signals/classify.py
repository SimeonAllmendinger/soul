"""Can the labels be predicted from the signals -- and from more than answer length?

Everything src/results needs, kept out of it so the parts that can leak are
tested once:

    feature_frame     the signal table + the normalized-time curves as one wide frame
    TASKS             which rows, which target: each source of uncertainty against
                      CONTROL, and the five-way task over all of them
    testability       per task, which corpora hold enough of every class to test it in
    FEATURE_SETS      length only | signals | signals + curves | the last at matched length
    StratumPercentile a transformer: each feature -> a randomized percentile within its
                      length stratum, fitted on the training fold only
    make_model        dummy | logistic regression | gradient-boosted trees | random forest,
                      as a Pipeline
    cross_validate_task, leave_one_source_out, group_importance

**The metric is within-stratum AUC.** Answer length separates the sources on its own:
pooled, length alone scores AUC 0.57-0.87 across the tasks here. So every
evaluation also reports `auc_within`, the one-vs-rest AUC counting only pairs of items in
the same length stratum (`stats.length_strata`). Length alone scores ~0.5 on it, and so
does anything a model learned *about* length -- which is what makes it the number to read.

A stricter variant, `auc_within_source`, counts only pairs from the same corpus *and* the
same length stratum. Cross-validation folds mix corpora, so a model can score within length
strata by recognising a corpus whose items are all one class; within one source there is no
corpus left to recognise. Its strata are thin, which biases small-sample estimates below 0.5,
so read it against the length-only row, not against 0.5.

That had to be the metric rather than a feature transform alone. Replacing features by
their within-stratum percentile (`StratumPercentile`, the "matched length" set) removes
length from each feature's marginal, and still two leaks got through on the real run:
tied values gave each stratum a fingerprint (fixed by randomizing ties, see the class),
and 24 signals jointly still let trees recognise the stratum -- pooled AUC 0.68, within-
stratum 0.59. Within-stratum AUC is immune to both, because inside a stratum there is no
stratum left to recognise. The matched set is kept as the construction-level control.

**The three models.** Logistic regression is the linear, interpretable baseline: if the
signature is a shift in a few signals, it finds it. Histogram gradient boosting captures
thresholds and interactions (a late collapse *and* a concentrated position profile) and
handles the few undefined signals natively. A random forest reaches the same interactions
by averaging deep, decorrelated trees instead of adding shallow ones in sequence, so it
overfits weak effects differently -- the check that a boosting result is not a boosting
artifact. It too takes the undefined signals as they are. A prior-predicting dummy anchors
chance.
Nothing is tuned: with ~5k items and weak effects, a tuning loop would mostly fit noise,
and the question is whether there is signal, not how much can be squeezed out.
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

#: The sources of uncertainty a prompt can carry (paper, Table 1). RARITY is a score
#: rather than a label and so is not one of them.
SOURCES = ("TASK", "CONTEXT", "ALEATORIC", "UNRESOLVED")

#: The classes of the five-way task: the four sources and the prompts carrying none. The
#: dataset's `profile` column assigns each prompt to exactly one of them, and the 116
#: prompts carrying a rarer combination of labels are MIXED and take part in no task.
LABELS = ("CONTROL", *SOURCES)
PROFILE = "profile"

# --- the frame ----------------------------------------------------------------


def curve_columns(name: str) -> list[str]:
    return [f"{name}_{i:02d}" for i in range(catalog.GRID)]


def feature_frame(signal_set) -> pd.DataFrame:
    """The merged table with the curves spread into columns, plus length and strata.

    The entropy curve is divided by its own start, H(tau)/H(0): its level is already
    `ent_start`, and the shape is what the curve adds. `held` and `nll` stay absolute.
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
    """Catalog signals that are defined and vary in this run. `ent_end` duplicates
    `final_entropy` whenever the model has no mask token, so it goes where they agree."""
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
    """One source against the prompts carrying none, which is the paper's "one vs Control"."""
    return Task(f"{source} vs CONTROL", f"is this prompt {source}, or does it carry no source?",
                lambda d: d[PROFILE].isin([source, "CONTROL"]),
                lambda d: d[PROFILE], (source, "CONTROL"))


TASKS: dict[str, Task] = {t.name: t for t in (
    Task("all labels", "which source of uncertainty, if any? (the five-way task)",
         lambda d: d[PROFILE].isin(LABELS), lambda d: d[PROFILE], LABELS),
    *(_vs_control(source) for source in SOURCES),
)}

#: Report order: the five-way task first, then one source at a time.
TASK_NAMES = tuple(TASKS)


def testability(df: pd.DataFrame, task: Task, min_per_class: int = 30) -> dict:
    """Which corpora hold at least `min_per_class` of every class of `task`.

    Two or more: the task can be tested within a corpus, and leave-one-source-out has
    something to hold out. One: every positive comes from that corpus, so a classifier
    cannot be told apart from a detector of the corpus with this data. None: not even that.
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
    matched: bool                       # percentile within length stratum first
    columns: Callable[[pd.DataFrame], list[str]]


def _defined_curves(df):
    """The curve points this run defines. An autoregressive model has no window with a
    shape, so every curve column is null there, and gradient boosting cannot bin a column
    with no values (logistic regression's imputer drops it silently)."""
    return [c for n in catalog.CURVES for c in curve_columns(n) if df[c].notna().any()]


FEATURE_SETS: dict[str, FeatureSet] = {f.name: f for f in (
    FeatureSet("length only", False, lambda d: LENGTH),
    FeatureSet("signals", False, signal_columns),
    FeatureSet("signals + curves", False, lambda d: signal_columns(d) + _defined_curves(d)),
    FeatureSet("signals + curves, matched length", True,
               lambda d: signal_columns(d) + _defined_curves(d)),
)}


def design(df: pd.DataFrame, feature_set: FeatureSet) -> pd.DataFrame:
    """The X a model sees: the feature columns, with the stratum in front when matched."""
    cols = feature_set.columns(df)
    return df[([STRATUM] if feature_set.matched else []) + cols]


class StratumPercentile(TransformerMixin, BaseEstimator):
    """Each feature -> a randomized percentile among *training* rows of the same stratum.

    Expects a DataFrame whose column `stratum` names the stratum; that column is dropped
    from the output. A stratum unseen in training falls back to all training rows. NaN
    stays NaN, so a signal undefined for an item is still undefined after the transform.

    **Why randomized.** A plain mid-percentile is (rank + ties/2) / n, and both n and the
    tie pattern belong to the stratum: on the real run 98% of the distinct values of
    transformed answer length occurred in one stratum only. A tree reads the stratum off
    the exact value, the stratum is length, and length alone then scored AUC 0.67 on a
    task where it carries none within strata (0.49). So a value tied with k training
    values -- or falling between two -- is placed uniformly at random inside its rank
    interval: (lo + U * (hi - lo + 1)) / (n + 1), U ~ Uniform(0, 1). Every stratum then
    maps to the same continuous Uniform(0, 1), and there is no fingerprint left to read.
    The draw is seeded, so a fitted pipeline transforms the same rows the same way.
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
        # Leaves of at least 20 items keep a fully grown tree from memorising single prompts;
        # "sqrt" features per split is the decorrelation that makes the average worth taking.
        # One thread: the entry points below already run one fit per process.
        return make_pipeline(*front, RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=20,
            class_weight="balanced_subsample", n_jobs=1, random_state=seed))
    raise ValueError(f"unknown model {kind!r}")


# --- evaluation ---------------------------------------------------------------
#
# Gradient boosting's OpenMP pool oversubscribes badly on a laptop's mixed cores: 5k rows
# took 30 s a fold with most of it in the kernel, and 4 s on one thread. Every entry point
# below runs its fits on one thread.


def scores(y_true, proba, classes, strata) -> dict:
    """Three numbers per evaluation, over rows aligned with `proba` (classes order):

    auc_within   one-vs-rest ROC AUC counting only pairs in the same length stratum,
                 macro over classes -- the headline: what the model knows beyond length
    auc          the same over all pairs, length included
    balanced_accuracy, f1_macro   of the argmax prediction
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(classes)[proba.argmax(1)]
    # One-vs-rest macro by hand: sklearn's multiclass form wants `labels` sorted, and the
    # grid-cell order is the design's, not the alphabet's. For two classes both
    # one-vs-rest AUCs are equal, so this is the plain AUC.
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

    Returns the fold-mean and fold-sd of every score, and the out-of-fold probabilities
    (`oof`, rows aligned with `y`/`index`, columns in `task.classes` order) for plots.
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
    # Within source x length, over the pooled out-of-fold scores (per fold those strata are
    # too thin). Stratified k-fold puts every corpus in every training fold, so a model can
    # score within length strata by recognising the corpus -- simpleqa is all knowledge gap.
    # Inside one source and one length stratum, the corpus is no longer there to recognise.
    source_strata = sub["corpus"].astype(str).to_numpy() + "|" + strata.astype(str)
    within_source = np.nanmean([stats.auroc_strata(oof[:, j], y.to_numpy() == c, source_strata)[0]
                                for j, c in enumerate(task.classes)])
    return {"task": task.name, "features": feature_set.name, "model": kind, "n": len(X),
            **{k: f[k].mean() for k in f}, **{f"{k}_sd": f[k].std() for k in f},
            "auc_within_source": float(within_source),
            "oof": oof, "y": y.to_numpy(), "index": sub.index.to_numpy(), "strata": strata}


def leave_one_source_out(df, task: Task, feature_set: FeatureSet, kind: str,
                         min_per_class: int = 30, seed: int = 0) -> pd.DataFrame:
    """Train on every other corpus, test on one: can the signature cross corpora?

    Only corpora with at least `min_per_class` items of every class are tested. A corpus
    missing a class entirely (SimpleQA carries no source at all) still trains the others.
    Each row keeps its held-out predictions (`proba`, columns in `task.classes` order, with
    `y`, `index` and `strata` row-aligned), so two classifiers can be compared item by item.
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
    """Family of every column: the catalog families, one group per curve, and length."""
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
    """Drop in held-out within-stratum AUC when one feature family is permuted.

    The family's columns are shuffled jointly -- so correlated signals inside it cannot
    cover for each other -- and only *within* each length stratum, so the permutation asks
    "what does this family add at a given length" instead of also scrambling length.
    Mean and sd over folds x repeats.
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

    The dummy runs once per task, on "length only": it ignores its features, so running
    it per feature set would only repeat the same number.
    """
    from joblib import Parallel, delayed

    tasks = list(TASKS.values()) if tasks is None else [TASKS[t] for t in tasks]
    feature_sets = (list(FEATURE_SETS.values()) if feature_sets is None
                    else [FEATURE_SETS[f] for f in feature_sets])
    jobs = [(t, f, m) for t in tasks for f in feature_sets for m in models
            if m != "dummy" or f.name == "length only"]
    return Parallel(n_jobs=n_jobs)(
        delayed(cross_validate_task)(df, t, f, m, folds, seed) for t, f, m in jobs)
