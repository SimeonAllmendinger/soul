"""LLaDA2.1-mini: masked block diffusion that rewrites slots it has already written.

`inclusionAI/LLaDA2.1-mini`, 16B MoE (~1.4B active), vocab 157,184, mask id 156895, torch,
bf16. The algorithm is `modeling_llada2_moe.LLaDA2MoeModelLM.generate`, transcribed here
over a batch dimension -- upstream indexes row 0 throughout (`x0[0]`, `mask_confidence[0]`,
`editing_transfer_index[0]`) and so runs one prompt per forward pass. Transcribing rather
than wrapping is what `illada` already does to LLaDA's loop, for the same reason.

The loop is written over [B, L] but the adapter does **not** declare BATCHED, and the
reason is `fastdllm`'s: this checkpoint aligns blocks to absolute positions, so
`prompt_length // block_length` reads the exact prompt length and decides how much of the
first block is prompt and how much is answer. Left-padding a batch to a common width moves
that split, and the row decodes differently from the way it would alone -- a different
answer, not a slower one, which is not what `--batch-size` is allowed to mean here. Rows
whose prompts tokenize to lengths congruent modulo `block_length` could share a pass
exactly; nothing arranges that today, so a ragged batch is refused rather than decoded.

What makes this model worth recording: every other masked sampler here ratchets, and this
one does not. On each pass it re-reads the whole block in flight and replaces a token it
already wrote whenever its confidence in a *different* token clears `editing_threshold`.
Nothing in the recorded planes changes for that -- `argmax_id` still holds what the model
would have picked -- but which step a slot settled on is no longer its first held step, so
reading the canvas back needs `posterior.replay`. See the paper, Section 4.1.

Two departures from upstream's `generate`, both deliberate:

  * `output_attentions=True` is dropped. Upstream asks for the attention weights on every
    forward and never looks at them.
  * `eos_early_stop` is not implemented (upstream defaults it off). A row that finishes
    early keeps being denoised in later blocks, and `record` trims those steps off the row
    -- which is the same arrangement `illada` runs under.

Probabilities follow upstream exactly, softmaxed in the logits' own dtype rather than
through `backends.torch.gather_prob`. float64 would be the better number, but the threshold
comparisons here decide whether a token is rewritten, so matching upstream matters more
than precision: the loop is held against the checkpoint's own implementation.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "inclusionAI/LLaDA2.1-mini"

MASK_TOKEN = "<|mask|>"          # id 156895

NEG_INF = -float("inf")


@dataclass
class Meta:
    """Model facts the recorder needs but should not have to introspect."""

    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """Upstream's defaults are the checkpoint's "quality mode", which is what is recorded.

    The threshold is a floor on confidence, so it runs the other way round from what
    "speed mode" suggests: `editing_threshold = 0.0` rewrites a slot on *any* change of
    argmax, and only a value above 1 -- which no probability reaches -- stops editing
    altogether. The editing-off control is `--editing-threshold 1.1`, not 0.

    No `steps`: the loop runs a block until it holds no masks and no edit fires, then
    spends up to `max_post_steps` further passes on it, so `T` comes out of the run. The
    `steps` argument upstream's `generate` accepts never reaches its loop.
    """

    gen_length: int = 256
    block_length: int = 32
    threshold: float = 0.7           # confidence to reveal a masked slot
    editing_threshold: float = 0.5   # confidence to rewrite a slot already written
    max_post_steps: int = 16         # refinement passes after a block holds no masks
    temperature: float = 0.0


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    """No shims. The checkpoint's remote code targets transformers 4.57.1 but builds on 5.x
    as shipped -- it takes its masks through `transformers.masking_utils` and its rotary
    through `rope_init_fn`, which are the two things that needed patching for iLLaDA and
    Fast-dLLM.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, trust_remote_code=True
    ).to(dev).eval()

    mask_id = tokenizer.convert_tokens_to_ids(MASK_TOKEN)
    if mask_id is None or mask_id == getattr(tokenizer, "unk_token_id", object()):
        raise ValueError(f"{model_id} has no {MASK_TOKEN} token")
    return model, tokenizer, Meta(mask_id=mask_id,
                                  vocab_size=model.config.vocab_size,
                                  model_id=model_id)


def block_mask(num_blocks, block_length, device, dtype):
    """Upstream's block-diagonal attention mask, built exactly as `generate` builds it.

    Additive and 0/1 rather than 0/-inf, which is upstream's own choice; the model hands a
    4D mask straight through to the attention (`create_bidirectional_mask` returns a
    prepared 4D mask as-is), where it is added to the scores. Reproduced rather than
    corrected, because the point of this adapter is to record what this checkpoint does.
    """
    tri = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    return (
        tri.repeat_interleave(block_length, dim=0)
        .repeat_interleave(block_length, dim=1)
        .unsqueeze(0)
        .unsqueeze(0)
    ).to(dtype)


def _padding(attn, width, dtype):
    """(additive pad bias [B, 1, 1, width], position ids [B, width]) or (None, None).

    ponytail: unreachable while the adapter does not declare BATCHED -- `record` passes no
    `attn`, and a ragged batch is refused above. Kept because the batching decision is open
    and this is the half of it that is already verified; delete it with `attn` and
    `test_padding_is_invisible_to_the_model` if batching is ruled out for good.

    The prompt is left-padded, so the pad sits at the low positions of every short row.
    The block mask is additive, so the pad is excluded by adding the dtype's minimum at
    those key positions rather than by multiplying a boolean through it.

    Positions are `cumsum - 1`, giving each row the absolute positions it would have had
    unpadded. Returning (None, None) when nothing was padded keeps an unpadded batch on
    exactly upstream's arithmetic, mask for mask.
    """
    if attn is None:
        return None, None
    full = torch.cat(
        [attn, torch.ones((attn.shape[0], width - attn.shape[1]),
                          dtype=attn.dtype, device=attn.device)],
        dim=1,
    )
    bias = torch.zeros((attn.shape[0], 1, 1, width), dtype=dtype, device=attn.device)
    bias.masked_fill_(full[:, None, None, :] == 0, torch.finfo(dtype).min)
    return bias, (full.cumsum(-1) - 1).clamp_(min=0)


def _confidence(logits):
    """(argmax, its probability), as upstream's sampler returns them at temperature 0.

    Softmaxed in the logits' own dtype, deliberately: see the module docstring.
    """
    token = logits.argmax(dim=-1)
    prob = F.softmax(logits, dim=-1).gather(-1, token.unsqueeze(-1)).squeeze(-1)
    return token, prob


@torch.no_grad()
def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams, attn=None):
    """Yield (step, block, logits, x, cols) after each denoising pass.

    Blocks are aligned to absolute positions and the first generated one is the block the
    prompt's tail sits in, so the answer does not start on a block boundary. Coverage grows
    as blocks open -- a pass over block `n` scores everything up to the end of that block
    and nothing beyond -- which is why this yields `cols` like `illada_var` rather than the
    whole canvas like `illada`.

    `x` is yielded trimmed to the answer canvas the recorder expects, `[B, P + gen_length]`,
    and after the transfer: `record.held_plane` reads the canvas as it stands at the end of
    the step.
    """
    if params.temperature != 0.0:
        # The recorder asserts final_ids against the canvas, and final_ids reads argmaxes.
        raise ValueError("temperature must be 0: a sampled token is not the step's argmax")

    if attn is not None and len(set(attn.sum(1).tolist())) > 1:
        # Blocks are absolute here, so a row padded to a wider prompt starts its answer at a
        # different offset inside its first block than it would alone. Refused rather than
        # decoded: the trajectory would silently depend on who shared the batch.
        raise ValueError(
            "llada21 cannot decode a ragged batch: its block grid is absolute, so padding "
            "a prompt to a common width changes where the answer starts inside its first "
            "block. Batch rows whose prompts tokenize to the same length."
        )

    device = prompt_ids.device
    batch, prompt_len = prompt_ids.shape
    mask_id, width = meta.mask_id, params.block_length
    gen = params.gen_length

    num_blocks = (prompt_len + gen + width - 1) // width
    total = num_blocks * width

    x = torch.full((batch, total), mask_id, dtype=prompt_ids.dtype, device=device)
    x[:, :prompt_len] = prompt_ids

    blocks = block_mask(num_blocks, width, device, model.dtype)
    pad_bias, pos_ids = _padding(attn, total, model.dtype)
    if pos_ids is None:
        pos_ids = torch.arange(total, device=device).unsqueeze(0)

    step = 0
    for block in range(prompt_len // width, num_blocks):
        end = (block + 1) * width
        lo = end - width

        attn_mask = blocks[:, :, :end, :end]
        if pad_bias is not None:
            attn_mask = attn_mask + pad_bias[:, :, :, :end]

        # Positions of this block that belong to the prompt: never masked, never editable.
        frozen = (torch.arange(lo, end, device=device) < prompt_len).expand(batch, width)

        # Everything the recorder keeps for this pass: the answer region up to this block's
        # end. `cols` and the logits slice are the same window, which `record` relies on.
        kept = min(gen, end - prompt_len)
        cols = np.arange(kept)

        post = torch.zeros(batch, dtype=torch.long, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)

        # Each pass reveals at least one blank -- the most confident one, unconditionally --
        # unless the model chooses the mask token itself, which writes the block back
        # exactly as it was. The loop is deterministic, so that is a hang and not a slow
        # run. A trained model never does it; an untrained or broken one does it every
        # pass. Bounded so it is a diagnosable error instead, as `fastdllm` bounds its own.
        budget = 2 * width + params.max_post_steps + 2
        spins = 0

        while True:
            spins += 1
            if spins > budget:
                raise RuntimeError(
                    f"block {block} made no progress in {spins} passes: the model keeps "
                    f"choosing mask id {mask_id}"
                )
            blk = x[:, lo:end]
            old = blk.clone()
            is_mask = blk == mask_id

            # A row whose block holds no masks is spending its refinement budget; upstream
            # counts before the pass and stops the block when the budget is gone.
            post += (~is_mask.any(1)).long()
            done |= post > params.max_post_steps
            if bool(done.all()):
                break

            logits = model(x[:, :end], attention_mask=attn_mask,
                           position_ids=pos_ids[:, :end]).logits
            x0, conf = _confidence(logits[:, lo:end, :])

            # Reveal: every masked slot over the threshold, or -- if a row has none -- its
            # single most confident one, so no row can stall.
            masked_conf = torch.where(is_mask, conf, torch.full_like(conf, NEG_INF))
            reveal = (masked_conf > params.threshold) & is_mask
            stalled = ~reveal.any(1) & is_mask.any(1)
            if bool(stalled.any()):
                rows = torch.nonzero(stalled, as_tuple=True)[0]
                reveal[rows, masked_conf[rows].argmax(1)] = True

            # Edit: a slot already written, not part of the prompt, where the model now
            # wants a different token and is sure enough to say so.
            edit = ~is_mask & ~frozen & (conf > params.editing_threshold) & (x0 != old)

            transfer = (reveal | edit) & ~done.unsqueeze(1)
            blk[transfer] = x0[transfer]

            # What this step wrote, over the same columns the logits cover. Handed to the
            # recorder rather than left to be re-derived: the rule above turns on `conf`,
            # softmaxed in the logits' own dtype, and the recorder stores that probability
            # in float32 for the entropy's sake. Near `editing_threshold` the two fall on
            # opposite sides, so a replay of the rule from the stored number contradicts
            # the decision made here. See the module docstring.
            wrote = torch.zeros((batch, kept), dtype=torch.bool, device=device)
            # `blk` spans absolute lo..end; the prompt's tail occupies the first block, so
            # only the part at or past `prompt_len` is an answer column at all.
            first = max(lo, prompt_len)
            if first < prompt_len + kept:
                wrote[:, first - prompt_len : min(end, prompt_len + kept) - prompt_len] = \
                    transfer[:, first - lo : min(end, prompt_len + kept) - lo]

            yield step, block, logits[:, prompt_len:prompt_len + kept], \
                x[:, :prompt_len + gen], cols, wrote.cpu().numpy()
            step += 1

            # Upstream's second exit: nothing left to reveal and nothing it wanted to edit.
            done |= ~is_mask.any(1) & ~edit.any(1)
