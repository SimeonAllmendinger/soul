"""LLaDA2.1-mini: masked block diffusion that can rewrite slots it has already written.

`inclusionAI/LLaDA2.1-mini`, 16B MoE (~1.4B active), vocab 157,184, mask id 156895, torch,
bf16. The algorithm is `modeling_llada2_moe.LLaDA2MoeModelLM.generate`, reimplemented over a
batch dimension. Wrapping is not possible: upstream does not return the per-step logits and
processes only row 0 (`x0[0]`, `mask_confidence[0]`, `editing_transfer_index[0]`).

Batches must consist of prompts of equal length. The checkpoint aligns blocks to absolute
positions, so `prompt_length // block_length` determines how the first block is divided
between prompt and answer. Left padding would change this division and thereby the decoded
answer. `record.batch_grid` forms batches of equal length, and `diffusion_steps` rejects all
others.

Unlike the other masked samplers, this model revises its output. At each pass it re-evaluates
the current block and replaces a written token if its confidence in a different token exceeds
`editing_threshold`. `argmax_id` still holds the model's preferred token, but the step at
which a slot settled is no longer its first held step. The adapter therefore records which
cells were written; see `posterior.replay` and the paper, Section 4.1.

Two deliberate differences from upstream's `generate`:

  * `output_attentions=True` is omitted, because upstream does not use the attention weights.
  * `eos_early_stop` is not implemented (off by default upstream). A row that finishes early
    is denoised further in later blocks, and `record` trims those steps.

Probabilities are computed as upstream does, with a softmax in the logits' dtype instead of
the float64 softmax in `backends.torch.gather_prob`. They are compared with thresholds that
decide whether a token is rewritten, so agreement with upstream takes precedence over
precision.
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
    """Model properties required by the recorder."""

    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """Upstream's defaults, which correspond to the checkpoint's "quality mode".

    `editing_threshold` is a lower bound on confidence: 0.0 rewrites a slot on any change of
    the argmax, and a value above 1 disables editing. The control without editing is therefore
    `--editing-threshold 1.1`.

    There is no `steps` parameter. A block is processed until it contains no masks and no edit
    fires, with at most `max_post_steps` further passes, so `T` is an outcome of the run.
    Upstream's `generate` accepts `steps` but does not use it in its loop.
    """

    gen_length: int = 256
    block_length: int = 32
    threshold: float = 0.7           # confidence to reveal a masked slot
    editing_threshold: float = 0.5   # confidence to rewrite a slot already written
    max_post_steps: int = 16         # refinement passes after a block holds no masks
    temperature: float = 0.0


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    """Load the checkpoint without modification. Its remote code targets transformers 4.57.1
    but also runs on 5.x, since it obtains its masks through `transformers.masking_utils` and
    its rotary embedding through `rope_init_fn`.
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
    """Upstream's block-causal attention mask, constructed as in `generate`.

    The mask contains 0/1 and is added to the attention scores (`create_bidirectional_mask`
    returns a prepared 4D mask unchanged), where 0/-inf would be conventional. This is
    upstream's behaviour and is reproduced here so that the recorded output matches the
    checkpoint's.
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

    Currently unused: `record` forms batches of equal length and passes no `attn`, and
    `diffusion_steps` rejects batches with unequal lengths. Retained in case padded batches are
    supported later.

    The prompt is left-padded. Since the block mask is additive, padded key positions are
    excluded by adding the dtype's minimum. Position ids are `cumsum - 1`, which gives each row
    the positions it would have without padding. (None, None) is returned if nothing was
    padded, so that an unpadded batch follows upstream's arithmetic exactly.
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
    """(argmax, its probability), as returned by upstream's sampler at temperature 0.

    The softmax uses the logits' dtype; see the module docstring.
    """
    token = logits.argmax(dim=-1)
    prob = F.softmax(logits, dim=-1).gather(-1, token.unsqueeze(-1)).squeeze(-1)
    return token, prob


@torch.no_grad()
def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams, attn=None):
    """Yield (step, block, logits, x, cols, wrote) after each denoising pass.

    Blocks are aligned to absolute positions, and generation starts in the block containing
    the end of the prompt, so the answer need not start at a block boundary. A pass over block
    `n` scores all positions up to the end of that block, which `cols` lists.

    `x` is yielded after the transfer and trimmed to the answer canvas `[B, P + gen_length]`,
    as `record.held_plane` expects. `wrote` marks the cells written in this pass.
    """
    if params.temperature != 0.0:
        # `final_ids` is derived from argmaxes and is compared with the canvas.
        raise ValueError("temperature must be 0: a sampled token is not the step's argmax")

    if attn is not None and len(set(attn.sum(1).tolist())) > 1:
        # Blocks are absolute, so padding would shift the start of the answer within its first
        # block, and the trajectory would depend on the other prompts in the batch.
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

        # Positions of this block that belong to the prompt are neither masked nor edited.
        frozen = (torch.arange(lo, end, device=device) < prompt_len).expand(batch, width)

        # The answer region up to the end of this block. `cols` and the logits slice must
        # cover the same columns.
        kept = min(gen, end - prompt_len)
        cols = np.arange(kept)

        post = torch.zeros(batch, dtype=torch.long, device=device)
        done = torch.zeros(batch, dtype=torch.bool, device=device)

        # Each pass reveals at least the most confident blank, unless the model predicts the
        # mask token itself, which leaves the block unchanged. The loop is deterministic and
        # would then not terminate. This can occur with an untrained or broken model, so the
        # number of passes is bounded and exceeding it raises an error.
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

            # A row whose block contains no masks uses up its refinement budget. As upstream,
            # the count is updated before the pass and the block stops once it is exceeded.
            post += (~is_mask.any(1)).long()
            done |= post > params.max_post_steps
            if bool(done.all()):
                break

            logits = model(x[:, :end], attention_mask=attn_mask,
                           position_ids=pos_ids[:, :end]).logits
            x0, conf = _confidence(logits[:, lo:end, :])

            # Reveal all masked slots above the threshold, or the most confident one if none
            # exceeds it.
            masked_conf = torch.where(is_mask, conf, torch.full_like(conf, NEG_INF))
            reveal = (masked_conf > params.threshold) & is_mask
            stalled = ~reveal.any(1) & is_mask.any(1)
            if bool(stalled.any()):
                rows = torch.nonzero(stalled, as_tuple=True)[0]
                reveal[rows, masked_conf[rows].argmax(1)] = True

            # Edit written answer slots where the model prefers a different token with
            # confidence above `editing_threshold`.
            edit = ~is_mask & ~frozen & (conf > params.editing_threshold) & (x0 != old)

            transfer = (reveal | edit) & ~done.unsqueeze(1)
            blk[transfer] = x0[transfer]

            # The cells written in this step, over the columns the logits cover. They are
            # passed to the recorder because they cannot be derived from the stored planes: the
            # rule above uses `conf` in the logits' dtype, whereas `max_prob` is stored in
            # float32, and the two can fall on opposite sides of `editing_threshold`.
            wrote = torch.zeros((batch, kept), dtype=torch.bool, device=device)
            # `blk` spans the absolute positions lo..end; only those at or past `prompt_len`
            # are answer columns.
            first = max(lo, prompt_len)
            if first < prompt_len + kept:
                wrote[:, first - prompt_len : min(end, prompt_len + kept) - prompt_len] = \
                    transfer[:, first - lo : min(end, prompt_len + kept) - lo]

            yield step, block, logits[:, prompt_len:prompt_len + kept], \
                x[:, :prompt_len + gen], cols, wrote.cpu().numpy()
            step += 1

            # Upstream's second exit: no masks left and no edit performed.
            done |= ~is_mask.any(1) & ~edit.any(1)
