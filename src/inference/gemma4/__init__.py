"""Gemma 4 adapter: DiffusionGemma's autoregressive counterpart, recorded by watching upstream
generate()."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# Records more than one prompt per forward pass. generate() batches natively, and a ragged
# batch needs only the padding mask `record.run` already builds.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams", "diffusion_steps", "load",
]
