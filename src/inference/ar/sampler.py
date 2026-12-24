"""Generic adapter for causal LMs that serve as autoregressive baselines.

The Gemma 4 adapter treats an autoregressive model as a degenerate masked sampler: one
column per step, no revision of emitted tokens, `mask_id = vocab_size`. This module reuses
that adapter and generalises model loading, so a further baseline requires only a model id.

Baselines are matched by architecture. Each diffusion model was built from a causal LM whose
config agrees in width, depth, vocabulary size and, for mixtures of experts, expert count:

    Dream-v0-Instruct-7B   <- Qwen/Qwen2.5-7B-Instruct      3584 wide, 28 layers, 152,064 vocab
    Nemotron-Diffusion-14B <- mistralai/Ministral-3-14B      5120 wide, 40 layers, 131,072 vocab

Dream's authors state the initialisation. Nemotron's model card names no base model; the
match is inferred from its config and remote code (`modeling_ministral.py`,
`Ministral3Model`).

LLaDA2.1-mini corresponds to inclusionAI/Ling-mini-2.0 (2048 wide, 20 layers, 256 experts)
but has no baseline here. Ling's remote code targets transformers 4.52. Under 5.16 it runs
with a degraded forward pass (4.2-4.7 nats per token on plain English, independent of the KV
cache and of eager or sdpa attention).

`qwen25` and `ministral3` wrap this module and define their own default model.
"""

import torch

from src.inference.backends.torch import resolve_device
from src.inference.gemma4.sampler import (  # noqa: F401  (re-exported: the adapter contract)
    Meta,
    SamplingParams,
    _generation_config,
    diffusion_steps,
)


def load(model_id: str, device=None):
    """(model, tokenizer, meta) for a causal LM, or the text path of a multimodal one.

    Ministral 3 is distributed as `Mistral3ForConditionalGeneration`, which
    `AutoModelForCausalLM` does not map, so it is loaded through the image-text auto class.
    The vocabulary size is taken from the model: Qwen2.5 pads its embedding beyond the
    tokenizer (152,064 against ~151,665), and `mask_id` must lie outside the logits' width.
    """
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                              AutoTokenizer)

    dev = resolve_device(device)
    arch = (AutoConfig.from_pretrained(model_id).architectures or [""])[0]
    auto = (AutoModelForImageTextToText if arch.endswith("ForConditionalGeneration")
            else AutoModelForCausalLM)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = auto.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()
    vocab = model.config.get_text_config().vocab_size
    return model, tokenizer, Meta(mask_id=vocab, vocab_size=vocab, model_id=model_id)
