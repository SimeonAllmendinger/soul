"""Qwen2.5-7B-Instruct: Dream-7B's autoregressive twin, through the generic AR adapter."""

from src.inference.ar.sampler import Meta, SamplingParams, diffusion_steps
from src.inference.ar.sampler import load as _load

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
BACKEND = "torch"
BATCHED = True     # generate() batches natively, as for gemma4


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    return _load(model_id, device)


__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams", "diffusion_steps", "load",
]
