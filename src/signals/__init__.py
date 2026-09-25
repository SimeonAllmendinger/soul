"""Stage 5: the signal table -- trajectories in, one analysis-ready row per prompt out.

`src.inference.features` reduces a posterior tensor to the paper's six scalars. This stage widens
that into the full catalog the hypothesis needs (the paper, Section 4.2): the paper
signals, the commit-step and positional variants, and the *temporal shape* family, which
reads each position's trajectory on normalized time so that prompts with different `T`
become comparable. It then joins the labels from `data/processed/dataset.jsonl` by id.

    catalog    one tensor -> {signal: float | None} and its normalized-time curves
    pipeline   one run  -> DataFrame + curves, merged with the labels, cached on disk
    stats      AUROC with DeLong intervals, residualized or length-stratified (numpy only)

Run:  python -m src.signals results/dgemma-full-set
"""
