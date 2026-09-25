"""Dream-7B adapter: masked diffusion, recorded by watching upstream's own loop."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# Records more than one prompt per forward pass. Nothing here had to be written over
# [B, L]: `diffusion_generate` already takes a padding mask, extends it over the canvas
# and derives the position indices from it, and its reveal budget is per row.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
