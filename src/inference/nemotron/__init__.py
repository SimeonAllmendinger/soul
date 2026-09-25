"""Nemotron-Labs-Diffusion 14B adapter: block diffusion over a KV-cached prefix."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# BATCHED on one condition, which `record.batch_grid` is what guarantees: every row of a
# batch has the same prompt length. Upstream's denoising attention drops the padding mask
# outright, so a padded row would attend its own padding and say nothing about it. The
# in-block stop that used to end a block for every row as soon as one finished is read per
# row now. See the sampler docstring.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
