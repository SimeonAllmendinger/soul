"""LLaDA2.1-mini adapter: masked block diffusion that rewrites slots it already wrote."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"
# BATCHED on one condition, which `record.batch_grid` is what guarantees: every row of a
# batch has the same prompt length. This checkpoint aligns its blocks to absolute
# positions, so `prompt_length // block_length` reads the exact prompt length and left
# padding to a common width would move where the answer sits inside its first block --
# a different answer, not a slower one, and `--batch-size` is an execution knob here.
# The loop refuses a ragged batch rather than quietly decoding one, which is what makes a
# regression in the grid loud; see the sampler docstring.
BATCHED = True

__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
