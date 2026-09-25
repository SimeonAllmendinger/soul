"""Record a language model's generation, then reduce it to per-prompt signals.

Reads `data/soul.jsonl`, writes one trajectory per prompt under `results/<run-id>/traj/`
and the signals derived from them to `results/<run-id>/signals.jsonl`.

The signals are measurements of the model's denoising behaviour, not a verdict about
which source of uncertainty a prompt has: the source is what the benchmark's labels
carry. They are the dependent variables the labels get tested against, which is why they
are keyed by (id, model, decoding policy) and never join the labels.
"""
