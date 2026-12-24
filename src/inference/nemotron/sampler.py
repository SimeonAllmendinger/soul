"""Nemotron-Labs-Diffusion 14B: block diffusion over a KV-cached prefix.

The checkpoint provides `modeling_nemotron_labs_diffusion.py` through `trust_remote_code`. Its
`generate()` computes the per-step logits but returns only `(output_ids, nfe)` and offers no
callback. `diffusion_steps` therefore reimplements the denoising loop as a generator,
following `generate()` lines 402-529.

The acceptance policy is not reimplemented. Both helpers are taken from the checkpoint's
module at run time:

    _get_num_transfer_tokens   number of positions a step may commit
    _get_transfer_index        selection of these positions: top-k confidence, threshold
                               filter, and one forced commit that guarantees progress

Three properties of the model determine the recorded planes:

    narrow plane      A forward pass covers only `x[:, block_slice]`. Closed blocks exist as
                      keys and values in the cache, and later blocks do not exist yet. `cols`
                      is the current block, and all other columns are NaN.
    cached prefix     The cached prefix was written by a causal forward pass with
                      `diffusion_lm` off (lines 504-509). Recomputing it bidirectionally, in
                      order to score more columns, would change keys and values and hence the
                      answer. The cache must therefore be kept.
    seeded columns    With `causal_context` on (the authors' default), the first position of a
                      block is not denoised but taken from the last logit of the causal pass
                      that closed the previous block (`mask_block[:, 0] = next_token[:, 0]`,
                      line 442). This logit is recorded for that column, because it determined
                      the token; otherwise `PosteriorTensor.final_ids` would disagree with the
                      canvas at block boundaries. The remaining logits of the causal pass are
                      next-token distributions over fixed positions and are not recorded.

Batching requires prompts of equal length, which `record.run` ensures.
`Ministral3Attention.forward` replaces `attention_mask` with `None` whenever `diffusion_lm` is
set (`modeling_ministral.py:168-179`), i.e. in every denoising pass, so padding would be
attended to without an error.

Upstream's EOS break within a block (lines 491-498) applies `.any()` over the batch, so one
finished row stops the block for all rows. Here the condition is evaluated per row.
"""

import sys
from dataclasses import dataclass

import numpy as np
import torch

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "nvidia/Nemotron-Labs-Diffusion-14B"


@dataclass
class Meta:
    """`stop_id` is specific to this adapter, whose loop ends a block once the answer has
    closed. It is resolved through `record.stop_ids`, which also determines `content_len`, so
    the loop and the EOS cut use the same token.
    """

    mask_id: int
    vocab_size: int
    model_id: str
    stop_id: int


@dataclass
class SamplingParams:
    """There is no `steps` parameter. Upstream sets `steps_per_block = block_length` (line 412)
    and leaves a block once it contains no masks, so `T` is an outcome of the run.
    """

    gen_length: int = 256          # -> max_new_tokens, a multiple of block_length
    block_length: int = 32         # config.block_size
    threshold: float = 0.9         # minimum confidence to commit a token
    temperature: float = 0.0
    # The authors' default. A field, so that it enters `decoding_key` and `manifest.json`, but
    # not a CLI flag, because disabling it changes the algorithm.
    causal_context: bool = True


def _upstream(model):
    """The checkpoint's own module, which provides the two helper functions.

    Taken from the loaded class, so the helpers match the loaded weights even if the hub
    revision changes.
    """
    return sys.modules[type(model).__module__]


def _set_diffusion_lm(model, value):
    """Upstream's `_set_diffusion_lm` (line 416): switches the attention between
    bidirectional denoising and the causal pass between blocks."""
    for layer in model.encoder.layers:
        if hasattr(layer.self_attn, "diffusion_lm"):
            layer.self_attn.diffusion_lm = value


def _seed(logit, temperature):
    """The next block's first token, from the last logit of a causal pass (upstream lines
    429-435 and 516-521)."""
    if temperature > 0:
        return torch.multinomial(torch.softmax(logit / temperature, dim=-1), num_samples=1)
    return torch.argmax(logit, dim=-1, keepdim=True)


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    """Load the checkpoint without modification. It declares transformers 5.0 and handles
    version differences itself."""
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from src.inference.record import stop_ids

    dev = resolve_device(device)
    cls = get_class_from_dynamic_module(
        "modeling_nemotron_labs_diffusion.NemotronLabsDiffusionModel", model_id
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = cls.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()

    ends = stop_ids(sys.modules[__name__], tokenizer, model)
    assert len(ends) == 1, (
        f"{model_id} names {sorted(ends)} as end-of-answer, but its loop takes a single "
        "eos_token_id; pick one here rather than letting the loop and the cut disagree"
    )
    return model, tokenizer, Meta(mask_id=int(model.config.mask_token_id),
                                  vocab_size=int(model.config.vocab_size),
                                  model_id=model_id,
                                  stop_id=int(next(iter(ends))))


@torch.no_grad()
def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams):
    """Yield (step, block, logits, x, cols) after each denoising step.

    `logits` covers `cols`, the current block, without the prompt. `x` is the canvas at full
    `gen_length`, yielded after the commit as `record.held_plane` expects. Blocks not yet
    appended hold `mask_id`.

    The model itself only receives the canvas up to the current block. The full width is
    yielded because `record.record` determines the canvas width `G` from the first step.
    """
    up = _upstream(model)
    B, P = prompt_ids.shape
    L = params.block_length
    if params.gen_length % L:
        raise ValueError(
            f"gen_length {params.gen_length} not divisible by block_length {L}"
        )
    mask_id = meta.mask_id

    x = torch.full((B, P + params.gen_length), mask_id,
                   dtype=prompt_ids.dtype, device=prompt_ids.device)
    x[:, :P] = prompt_ids

    # Prefill: the KV cache for the prompt and the seed of the first block.
    if params.causal_context:
        _set_diffusion_lm(model, False)
    out = model(prompt_ids, use_cache=True, use_causal_mask=params.causal_context)
    past = out.past_key_values
    seed_logit = None
    if params.causal_context:
        _set_diffusion_lm(model, True)
        seed_logit = out.logits[:, -1, :]

    step = 0
    for block in range(params.gen_length // L):
        lo = P + block * L
        blk = slice(lo, lo + L)
        cols = np.arange(block * L, (block + 1) * L)

        if params.causal_context:
            x[:, lo] = _seed(seed_logit, params.temperature)[:, 0]

        schedule = up._get_num_transfer_tokens(x[:, blk] == mask_id, L)
        # Tracked per row. Upstream's stopping condition below uses `.any()` over the batch, so
        # one finished row would end the block while other rows still contain masks. A finished
        # row receives no further transfers, so its block is identical to that of a run with
        # batch size one. `record.record` trims the additional steps.
        done = torch.zeros(B, dtype=torch.bool, device=x.device)

        for i in range(L):
            mask_index = x[:, blk] == mask_id
            if mask_index.sum() == 0:
                break

            logits = model(x[:, blk], past_key_values=past, use_cache=False).logits

            x0, transfer = up._get_transfer_index(
                logits, params.temperature, mask_index, x[:, blk],
                num_transfer_tokens=schedule[:, i], threshold=params.threshold,
            )
            cur = x[:, blk].clone()
            transfer = transfer & ~done.unsqueeze(1)
            cur[transfer] = x0[transfer]
            x[:, blk] = cur

            # The seeded column was determined by the causal pass, so the logit of that pass is
            # recorded for it.
            if params.causal_context and i == 0:
                out_logits = torch.cat([seed_logit.unsqueeze(1), logits[:, 1:]], dim=1)
            else:
                out_logits = logits

            yield step, block, out_logits, x, cols
            step += 1

            # Upstream's stopping condition within a block (lines 491-498), evaluated per row: a
            # row is finished once the block contains a stop token with no blank before it. Any
            # remaining masks lie after the end of the answer and are removed by the EOS cut. At
            # batch size one this is identical to upstream.
            block_tokens = x[:, blk]
            eos_mask = block_tokens == meta.stop_id
            after_eos = eos_mask.cumsum(dim=1).bool()
            blank_before = (block_tokens == mask_id) & ~after_eos
            done |= eos_mask.any(dim=1) & ~blank_before.any(dim=1)
            if bool(done.all()):
                break

        # The causal pass that closes the block writes it to the cache and provides the seed of
        # the next block. Of its logits, only the seed's is recorded.
        if params.causal_context:
            _set_diffusion_lm(model, False)
        out = model(x[:, blk], past_key_values=past, use_cache=True,
                    use_causal_mask=params.causal_context)
        past = out.past_key_values
        if params.causal_context:
            _set_diffusion_lm(model, True)
            seed_logit = out.logits[:, -1, :]

        if bool((x[:, P : lo + L] == meta.stop_id).any(dim=1).all()):
            return
