"""    python -m src.probe --run results/dgemma

Cross-validates the convolutional probe on every task of `classify.TASKS` and writes
`probe_results.jsonl` beside the run, in the shape `classify.cross_validate_task`
produces, so probe rows and signal rows concatenate into one table.

    --tasks "CONTEXT vs CONTROL,all labels"   a subset, by name
    --baselines                               also run the signal classifiers
    --limit 500                               a quick pass over the first N trajectories
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.probe import data as probe_data, evaluate
from src.signals import classify, pipeline

DROP = ("oof", "y", "index", "strata")          # arrays: useful in memory, not in jsonl


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.probe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="results/<run-id>: one recorded model")
    ap.add_argument("--dataset", default=str(pipeline.DEFAULT_DATASET))
    ap.add_argument("--tasks", default=",".join(classify.TASK_NAMES))
    ap.add_argument("--baselines", action="store_true",
                    help="also run the signal classifiers, for the same-table comparison")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    tasks = [classify.TASKS[t.strip()] for t in args.tasks.split(",") if t.strip()]

    df = classify.feature_frame(pipeline.build(run_dir, args.dataset))
    ids, X = probe_data.arrays(run_dir, limit=args.limit, cache=not args.no_cache)
    df, X = probe_data.align(df, ids, X)
    print(f"{len(df)} trajectories with both a shape and a signal row, X{X.shape}\n")

    rows = []
    if args.baselines:
        print("signal classifiers ...")
        for task in tasks:
            for fs in classify.FEATURE_SETS.values():
                for kind in ("dummy", "logistic regression") if fs.name == "length only" \
                        else ("logistic regression", "gradient boosting"):
                    rows.append(classify.cross_validate_task(df, task, fs, kind,
                                                             args.folds, args.seed))

    for task in tasks:
        print(f"probe: {task.name}", flush=True)
        rows.append(evaluate.cross_validate(df, X, task, folds=args.folds, seed=args.seed,
                                            epochs=args.epochs))

    table = pd.DataFrame([{k: v for k, v in r.items() if k not in DROP} for r in rows])
    out = run_dir / "probe_results.jsonl"
    table.to_json(out, orient="records", lines=True)

    cols = [c for c in ("task", "features", "model", "n", "auc_within", "auc_within_sd",
                        "auc_within_source", "auc") if c in table]
    with pd.option_context("display.width", 200):
        print("\n", table[cols].round(3).to_string(index=False))
    print(f"\nwrote {out}")
    print("read auc_within_source first; `auc` counts answer length and corpus, and will "
          "flatter anything that detects either.")


if __name__ == "__main__":
    main()
