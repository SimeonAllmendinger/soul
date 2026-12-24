"""Ministral-3-14B-Instruct: the autoregressive baseline for Nemotron-Diffusion-14B, using the
generic AR adapter. The BF16 release is used because the default repository contains FP8
weights, whereas all other models are recorded in bf16."""

from src.inference.ar.sampler import Meta, SamplingParams, diffusion_steps
from src.inference.ar.sampler import load as _load

DEFAULT_MODEL_ID = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
BACKEND = "torch"
BATCHED = True     # generate() batches natively, as for gemma4


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    return _load(model_id, device)


__all__ = [
    "BACKEND", "BATCHED", "DEFAULT_MODEL_ID", "Meta", "SamplingParams", "diffusion_steps", "load",
]
