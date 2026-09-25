"""Any causal LM, recorded as the autoregressive twin of a diffusion model.

Gemma 4's adapter already reads an autoregressive model as the degenerate masked sampler --
one column per step, a ratchet, `mask_id = vocab_size` -- and none of that is Gemma's. What
is Gemma's is how the checkpoint loads: a multimodal class and a nested text config. This
module is that adapter with the load made generic, so a second or third AR baseline is a
model id rather than another copy.

The twins are chosen by architecture, not by benchmark. Each diffusion model here was built
from a causal LM, and its config matches that model's on width, depth, vocabulary and, for a
mixture of experts, expert count:

    Dream-v0-Instruct-7B   <- Qwen/Qwen2.5-7B-Instruct      3584 wide, 28 layers, 152,064 vocab
    Nemotron-Diffusion-14B <- mistralai/Ministral-3-14B      5120 wide, 40 layers, 131,072 vocab

Dream's authors state the initialisation. Nemotron's card names no base; its config and its
remote code (`modeling_ministral.py`, `Ministral3Model`) are the evidence.

LLaDA2.1-mini has one too, inclusionAI/Ling-mini-2.0 (2048 wide, 20 layers, 256 experts), and
is left without it. Ling's remote code targets transformers 4.52; on 5.16 it builds and runs
but its forward is degraded -- 4.2-4.7 nats per token on plain English, the same garbage with
the KV cache on or off and under eager or sdpa attention -- so it cannot stand in as a twin.

`qwen25` and `ministral3` are thin packages over this one, so each keeps its own default model,
run name and display name.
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

    Ministral 3 ships as `Mistral3ForConditionalGeneration`, a vision tower beside the LM, which
    `AutoModelForCausalLM` does not map; it loads whole through the image-text auto class, as
    Gemma 4 does through its own. The vocabulary is the model's, not the tokenizer's: Qwen2.5's embedding is padded past its tokenizer (152,064 against ~151,665),
    and `mask_id` has to be an id no logit row can name, which only the logits' width decides.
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
