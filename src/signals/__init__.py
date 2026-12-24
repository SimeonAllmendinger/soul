"""Signal table: one row per prompt, computed from the recorded trajectories.

`src.inference.features` reduces a posterior tensor to a small set of scalars. This package
computes the full catalog (see the paper, Section 4.2), including positional and temporal
signals. The latter use normalized time, so that prompts with different `T` are comparable. The
labels from `data/soul.jsonl` are joined by id.

    catalog    one tensor -> {signal: float | None} and its normalized-time curves
    pipeline   one run  -> DataFrame + curves, merged with the labels, cached on disk
    stats      AUROC with DeLong intervals, residualized or length-stratified

Run:  python -m src.signals results/dgemma-full-set
"""
