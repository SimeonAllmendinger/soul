"""Generic adapter for autoregressive causal LMs."""

from .sampler import Meta, SamplingParams, diffusion_steps, load

__all__ = ["Meta", "SamplingParams", "diffusion_steps", "load"]
