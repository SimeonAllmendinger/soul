"""Nemotron-Labs-Diffusion 14B adapter: block diffusion over a KV-cached prefix."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# Batching requires equal prompt lengths within a batch, which `record.batch_grid`
# guarantees. Upstream's denoising attention discards the padding mask, so padded rows would
# attend to their padding without an error. See the sampler docstring.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
