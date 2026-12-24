"""Dream-7B adapter: masked diffusion, recorded from the upstream sampling loop."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# Supports several prompts per forward pass: `diffusion_generate` accepts a padding mask,
# extends it over the canvas, derives the position indices from it, and applies its reveal
# budget per row.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
