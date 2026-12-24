"""Compute the paper's main table from recorded runs.

`python -m src.results` fits the signal classifiers and, with `--probe`, the convolutional
probe on each run directory, and writes one row per (model, task, approach) with

    auc_within_source   AUROC over pairs from the same corpus and answer-length bin
    auc_within, auc     the same within length only, and pooled over all pairs
    boot_lo, boot_hi    a 95% interval from the paired bootstrap of `signals.stats`
    p_vs_length         against the same model's length-only baseline, Holm-corrected
    p_vs_twin           diffusion against its matched causal LM, Holm-corrected

All metrics are computed by `src/signals/classify.py` and `src/probe`.
"""
