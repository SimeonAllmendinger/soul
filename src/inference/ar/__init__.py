"""Generic autoregressive adapter: any causal LM, recorded the way Gemma 4 is."""

from .sampler import Meta, SamplingParams, diffusion_steps, load

__all__ = ["Meta", "SamplingParams", "diffusion_steps", "load"]
