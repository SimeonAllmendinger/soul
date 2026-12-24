"""Gemma 4 adapter: the autoregressive counterpart of DiffusionGemma, recorded from upstream
generate()."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# Supports several prompts per forward pass; generate() batches natively and needs only the
# padding mask from `record.run`.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams", "diffusion_steps", "load",
]
