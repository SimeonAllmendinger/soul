"""DiffusionGemma adapter: multinomial diffusion, recorded by watching upstream generate()."""

from .sampler import (
    DEFAULT_MODEL_ID,
    Meta,
    SamplingParams,
    diffusion_steps,
    load,
)

BACKEND = "torch"

__all__ = [
    "BACKEND", "DEFAULT_MODEL_ID", "Meta", "SamplingParams",
    "diffusion_steps", "load",
]
