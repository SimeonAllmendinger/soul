"""    python -m src.results --runs results/dgemma results/gemma4 --out results/table.csv

One row per (model, task, approach). See `src/results` for the columns.

    --probe          also fit the convolutional probe (slow: folds x tasks x models)
    --tasks          a subset of `classify.TASK_NAMES`, comma-separated
    --no-bootstrap   skip the intervals and the tests
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.signals import classify, pipeline, stats

#: Display names, keyed by the sampler that recorded the run.
MODEL_NAMES = {"diffusiongemma": "DiffusionGemma", "dream": "Dream", "nemotron": "Nemotron",
               "llada21": "LLaDA2.1", "gemma4": "Gemma 4", "qwen25": "Qwen2.5",
               "ministral3": "Ministral 3"}

#: Each diffusion LM and the causal LM with the same width, depth, vocabulary and tokenizer.
TWINS = {"DiffusionGemma": "Gemma 4", "Dream": "Qwen2.5", "Nemotron": "Ministral 3"}

METRIC = "auc_within_source"
N_BOOT = 1000
CLASSIFIERS = ("logistic regression", "gradient boosting", "random forest")
SIGNAL_SETS = ("signals", "signals + curves")


def load(run_dir: Path, dataset) -> dict:
    """The feature frame of one run, named by its sampler."""
    signal_set = pipeline.build(run_dir, dataset)
    name = MODEL_NAMES.get(pipeline.manifest(run_dir)["sampler"], run_dir.name)
    return {"name": name, "run": run_dir, "df": classify.feature_frame(signal_set)}


def fit_signals(df, tasks, folds, seed):
    """Every (task, feature set, classifier), as `classify.run_grid` returns them."""
    return classify.run_grid(df, tasks=[t.name for t in tasks],
                             feature_sets=["length only", *SIGNAL_SETS],
                             models=CLASSIFIERS, folds=folds, seed=seed)


def best(fits, task_name, feature_sets):
    """The configuration with the highest headline metric among `feature_sets`."""
    pool = [x for x in fits if x["task"] == task_name and x["features"] in feature_sets]
    return max(pool, key=lambda x: x[METRIC]) if pool else None


def draws(picks):
    """{label: [N_BOOT] AUROC}, using one shared set of Poisson weights over the prompts.

    `picks` maps a label to (task, fit, frame). All classifiers score the same prompts, each in
    its own strata. Draws are paired by prompt id.
    """
    ref, weights, out = None, None, {}
    for label, (task, x, df) in picks.items():
        rows = df.loc[x["index"]]
        ids = rows["id"].to_numpy()
        if ref is None:
            ref, weights = pd.Index(ids), stats.bootstrap_weights(len(ids), N_BOOT)
        order = pd.Index(ids).get_indexer(ref)
        if len(ids) != len(ref) or (order < 0).any():
            raise ValueError(f"{label} scored a different set of prompts")
        strata = rows["stratum_corpus_len"].to_numpy()[order]
        classes = task.classes[:1] if task.binary else task.classes
        out[label] = np.mean([stats.auroc_strata_boot(x["oof"][order, j], (x["y"] == c)[order],
                                                      strata, weights)
                              for j, c in enumerate(classes)], axis=0)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.results", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--dataset", default=str(pipeline.DEFAULT_DATASET))
    ap.add_argument("--out", type=Path, default=Path("results/table.csv"))
    ap.add_argument("--tasks", default=",".join(classify.TASK_NAMES))
    ap.add_argument("--probe", action="store_true", help="also fit the convolutional probe")
    ap.add_argument("--no-bootstrap", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    tasks = [classify.TASKS[t.strip()] for t in args.tasks.split(",") if t.strip()]
    runs = {}
    for run_dir in args.runs:
        run = load(run_dir, args.dataset)
        if args.probe:
            # The probe omits trajectories without a shape. All approaches are fitted on the
            # remaining rows, so that the paired tests compare the same prompts.
            from src.probe import data as probe_data, evaluate

            ids, X = probe_data.arrays(run_dir)
            run["df"], Xa = probe_data.align(run["df"], ids, X)
        print(f"{run['name']}: {len(run['df'])} prompts", flush=True)
        run["fits"] = fit_signals(run["df"], tasks, args.folds, args.seed)
        if args.probe:
            run["probe"] = {t.name: evaluate.cross_validate(run["df"], Xa, t, folds=args.folds,
                                                            seed=args.seed) for t in tasks}
        runs[run["name"]] = run

    rows = []
    for task in tasks:
        picks = {}
        for name, run in runs.items():
            df = run["df"]
            picks[(name, "signals")] = (task, best(run["fits"], task.name, SIGNAL_SETS), df)
            picks[(name, "length only")] = (task, best(run["fits"], task.name, ("length only",)), df)
            if args.probe:
                picks[(name, "probe")] = (task, run["probe"][task.name], df)

        boots, p_length, p_twin = {}, {}, {}
        if not args.no_bootstrap:
            d = draws(picks)
            boots.update(d)
            for approach in ("signals", "probe") if args.probe else ("signals",):
                names = list(runs)
                for name, p in zip(names, stats.holm([stats.paired_p(d[(n, approach)],
                                                                     d[(n, "length only")])
                                                      for n in names])):
                    p_length[(name, approach)] = p
                pairs = [(dm, ar) for dm, ar in TWINS.items() if dm in runs and ar in runs]
                for (dm, ar), p in zip(pairs, stats.holm([stats.paired_p(d[(dm, approach)],
                                                                         d[(ar, approach)])
                                                          for dm, ar in pairs])):
                    p_twin[(dm, approach)] = p_twin[(ar, approach)] = p

        for (name, approach), (_, x, _df) in picks.items():
            if x is None:
                continue
            draw = boots.get((name, approach))
            rows.append({
                "task": task.name, "model": name, "approach": approach,
                "features": x["features"], "classifier": x["model"], "n": x["n"],
                **{k: x[k] for k in (METRIC, "auc_within", "auc")},
                "boot_lo": np.nanpercentile(draw, 2.5) if draw is not None else np.nan,
                "boot_hi": np.nanpercentile(draw, 97.5) if draw is not None else np.nan,
                "twin": TWINS.get(name) or next((dm for dm, ar in TWINS.items() if ar == name), None),
                "p_vs_length": p_length.get((name, approach), np.nan),
                "p_vs_twin": p_twin.get((name, approach), np.nan),
            })

    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    wide = table.pivot_table(index=["approach", "model"], columns="task", values=METRIC)
    with pd.option_context("display.width", 200):
        print("\n", wide.round(3).to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
