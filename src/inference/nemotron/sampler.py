"""Nemotron-Labs-Diffusion 14B: block diffusion over a KV-cached prefix.

The checkpoint ships its own `modeling_nemotron_labs_diffusion.py` through
`trust_remote_code`, and its `generate()` computes exactly the per-step logits we want but
returns only `(output_ids, nfe)` -- no hook, no callback, no yield, and the denoising loop
is inline. So `diffusion_steps` below reimplements that loop as a generator, following
`generate()` lines 402-529.

What is *not* reimplemented is every decision the loop makes. Both helpers come off the
checkpoint's own module at run time:

    _get_num_transfer_tokens   how many positions a step may commit
    _get_transfer_index        which ones -- top-k confidence, the threshold filter, and
                               the forced keep that guarantees progress

so the acceptance policy is the authors' code, not a transcription of it. What is ours is
the bookkeeping around it: the canvas the recorder sees, and the yield.

Three properties of the model decide how this lands in the tensor.

    narrow plane      a step's forward covers `x[:, block_slice]` and nothing else; the
                      closed blocks are keys and values in the cache, with no head running
                      over them, and the blocks ahead do not exist yet. So `cols` is the
                      block in flight and everything else is NaN -- by necessity, exactly
                      as for DiffusionGemma, not by any policy of ours.
    keep the cache    Fast-dLLM's adapter switches its cache off to widen the plane and
                      argues it changes nothing. That argument does not transfer. Here the
                      cached prefix was written by a *causal* forward with `diffusion_lm`
                      off (line 504-509); recomputing it bidirectionally would give
                      different keys, different values and a different answer. Widening
                      this plane means running a different model.
    seeded columns    with `causal_context` on -- the authors' default -- the first
                      position of every block is not denoised at all: it is sampled from
                      the last logit of the causal pass that closed the previous block
                      (`mask_block[:, 0] = next_token[:, 0]`, line 442). That logit is what
                      this adapter records for that column, because it is the distribution
                      that decided the token. The rest of the causal pass is not recorded:
                      it is a shifted next-token distribution over positions already fixed,
                      a different quantity from the denoising distribution the plane holds.
                      Without this, `PosteriorTensor.final_ids` would disagree with the canvas at
                      every block boundary and `record.run` would refuse the trajectory.

`BATCHED`, but only because nothing is ever padded. Two things in upstream's loop couple
the rows. One is not ours to fix: `Ministral3Attention.forward` replaces `attention_mask`
with `None` whenever `diffusion_lm` is set (`modeling_ministral.py:168-179`), which is
every denoising pass, so left padding would be attended and the damage would be silent.
`record.run` batches only prompts of identical length, so no padding exists to be attended
and the question does not arise; we still pin the upstream
behaviour, because it is what the equal-length requirement rests on.

The other was ours: the in-block EOS break (line 491-498) is `.any()` over the batch, so
one row finishing stopped the block for every row. It is read per row below.
"""

import sys
from dataclasses import dataclass

import numpy as np
import torch

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "nvidia/Nemotron-Labs-Diffusion-14B"


@dataclass
class Meta:
    """`stop_id` is this adapter's alone: the loop below ends a block early once an
    answer has closed, so it has to know at generation time what closes one. It is
    resolved through `record.stop_ids`, the same function that later fixes `content_len`,
    so the step the loop stops on and the position the cut lands on cannot disagree.
    """

    mask_id: int
    vocab_size: int
    model_id: str
    stop_id: int


@dataclass
class SamplingParams:
    """No `steps`. Upstream fixes `steps_per_block = block_length` (line 412) and breaks
    out as soon as a block holds no masks, so `T` comes out of the run.
    """

    gen_length: int = 256          # -> max_new_tokens, a ceiling in whole blocks
    block_length: int = 32         # config.block_size
    threshold: float = 0.9         # commit anything at least this confident
    temperature: float = 0.0
    # The authors' default, and a decoding parameter rather than a constant so that it
    # reaches `decoding_key` and `manifest.json`. Deliberately not a CLI flag: turning it
    # off changes the algorithm, not the run.
    causal_context: bool = True


def _upstream(model):
    """The checkpoint's own module, for the two helpers this loop delegates to.

    Taken off the loaded class rather than re-fetched, so the helpers are the ones that
    came with these weights even if the hub revision moves underneath us.
    """
    return sys.modules[type(model).__module__]


def _set_diffusion_lm(model, value):
    """Upstream's own `_set_diffusion_lm` (line 416): the attention switch that turns the
    stack from bidirectional denoising into causal AR between blocks."""
    for layer in model.encoder.layers:
        if hasattr(layer.self_attn, "diffusion_lm"):
            layer.self_attn.diffusion_lm = value


def _seed(logit, temperature):
    """The next block's first token, from the last logit of a causal pass. Upstream's
    lines 429-435, which is also lines 516-521."""
    if temperature > 0:
        return torch.multinomial(torch.softmax(logit / temperature, dim=-1), num_samples=1)
    return torch.argmax(logit, dim=-1, keepdim=True)


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    """No shims. The checkpoint declares transformers 5.0 and ships its own cross-version
    compatibility handling, which is the whole difference from Fast-dLLM and iLLaDA."""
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

    `logits` covers exactly `cols`, the block in flight, and is already stripped of the
    prompt. `x` is the whole ceiling-width canvas, yielded after the commit, which is the
    lag `record.held_plane` expects; blocks not yet appended stay at `mask_id`, which is
    what "never generated" looks like and is what `content_len` records.

    The canvas the *model* sees is only ever `x[:, :P + (block + 1) * block_length]` --
    the ceiling exists solely in what this yields, because `record.record` fixes the
    canvas width `G` from the first step. That split is `illada_var`'s.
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

    # The prefill: the KV cache for the prompt, and the first block's seed.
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
        # Per row, not per batch. Upstream's in-block stop below is `.any()` over the
        # batch, so one row closing its answer ended the block for every row and left the
        # others holding masks mid-answer. Frozen here instead: a done row takes no more
        # transfers, so its block holds exactly what it held when it stopped, and the
        # causal pass that closes the block sees what a solo run would have given it. The
        # passes it sits through are extra recorded steps, which `record.record` trims off
        # the row.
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

            # The seeded column was decided by the causal pass, not by this one. Its own
            # logit is the distribution the token came from, so that is what the plane
            # gets; the denoising logits there are the model re-reading a settled cell.
            if params.causal_context and i == 0:
                out_logits = torch.cat([seed_logit.unsqueeze(1), logits[:, 1:]], dim=1)
            else:
                out_logits = logits

            yield step, block, out_logits, x, cols
            step += 1

            # Upstream's in-block stop (line 491-498), read per row: a block stops being
            # refined once an answer in it has closed with nothing left blank before the
            # stop token. Everything it leaves masked sits past that answer's end and is
            # removed by the EOS cut. Upstream's `.any()` over the batch is the one thing
            # here that is not verbatim -- at batch one the two are the same test.
            block_tokens = x[:, blk]
            eos_mask = block_tokens == meta.stop_id
            after_eos = eos_mask.cumsum(dim=1).bool()
            blank_before = (block_tokens == mask_id) & ~after_eos
            done |= eos_mask.any(dim=1) & ~blank_before.any(dim=1)
            if bool(done.all()):
                break

        # The causal pass that closes the block: it writes the block into the cache and
        # draws the next block's seed. It runs because the algorithm runs it; its logits
        # are not recorded, bar the one that becomes a seed.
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
