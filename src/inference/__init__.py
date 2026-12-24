"""Record a language model's generation and reduce it to per-prompt signals.

Reads `data/soul.jsonl` and writes one trajectory per prompt to `results/<run-id>/traj/`
and the derived signals to `results/<run-id>/signals.jsonl`.

The signals measure the model's denoising behaviour. They do not assign a source of
uncertainty to a prompt; the benchmark labels do. Signals are keyed by
(id, model, decoding policy).
"""
