"""LLaDA2.1-mini adapter: masked block diffusion with editing of written slots."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# Batching requires equal prompt lengths within a batch, which `record.batch_grid`
# guarantees. The checkpoint aligns its blocks to absolute positions, so left padding would
# shift the start of the answer within its first block and change the output. The sampler
# rejects batches with unequal lengths.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
