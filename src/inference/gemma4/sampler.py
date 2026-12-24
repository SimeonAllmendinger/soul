"""Gemma 4 26B-A4B: the autoregressive baseline for DiffusionGemma.

DiffusionGemma's model card names this model as its base ("based on the 26B A4B
Mixture-of-Experts Gemma 4 architecture"). The text configs agree in all dimensions (30
layers, 128 experts with 8 active, a 1024-token sliding window, a 262k vocabulary), the
tokenizer files are byte-identical, and both models end a turn on the same three ids. They
differ in the decoding objective they were trained for, and consequently in their weights:
DiffusionGemma scores below Gemma 4 on all but one benchmark reported in its model card.

An autoregressive model can be represented as a degenerate masked sampler that fills the
leftmost blank at every step and never revises it. The stored format then applies unchanged:

    one column per step   A forward pass yields only the distribution of the next position, so
                          step t scores column t. The plane is diagonal, and T equals the
                          answer length.
    monotone canvas       An emitted token is final. `held` is derived from the canvas as for a
                          masked model, `commit_step` is the step at which a column was scored,
                          and CommitNLL equals the mean token NLL.
    no mask token         Slots not yet generated hold `vocab_size`, which no logit can index.
                          The value must be non-negative, because `mask_id >= 0` indicates a
                          monotone canvas to the format.

There is no denoising time: every column is scored once, so every normalized-time window is a
single step, and the shape and dynamics signals of `src.signals.catalog` that need a longer
window are None. The baseline thus represents the absence of temporal information.

`generate()` runs unmodified with greedy decoding and returns each step's logits before any
logits processor (`output_logits`). They are buffered: 512 steps at a 262k vocabulary take
about 0.5 GB of float32 per row.

The chat templates differ in one respect. With thinking disabled, Gemma 4's template ends the
prompt with an empty thought channel, `<|channel>thought\\n<channel|>`, whereas
DiffusionGemma's template ends before it and the model generates these four tokens itself.
A DiffusionGemma answer therefore contains four near-certain positions (0-3) that a Gemma 4
answer does not.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"

# STOP_TOKEN is not defined: the generation_config names three ids, which `record.stop_ids`
# reads from the model.


@dataclass
class Meta:
    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """Greedy decoding is fixed. The format reconstructs a column's token as the argmax at its
    commit step (`PosteriorTensor.final_ids`), which need not equal a sampled token, and
    `record.run` rejects trajectories where the two differ.

    The checkpoint's sampling defaults (temperature 1, top-k 64, top-p 0.95) are not used in
    greedy decoding; transformers issues one warning about this per process.
    """

    gen_length: int = 256      # -> max_new_tokens; same default as DiffusionGemma


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    dev = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Loaded with the checkpoint's own class, including ~1 GB of vision weights that text
    # prompts do not use. A text-only class would require remapping the weights.
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(dev).eval()
    vocab = model.config.text_config.vocab_size
    return model, tokenizer, Meta(mask_id=vocab, vocab_size=vocab, model_id=model_id)


def _generation_config(model, params: SamplingParams):
    """The checkpoint's config with greedy decoding, `gen_length` as limit, and raw logits."""
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = params.gen_length
    gc.max_length = None            # max_new_tokens determines the limit
    gc.do_sample = False
    # Logits processors remain active in greedy decoding and can change the argmax. Qwen2.5
    # sets repetition_penalty=1.05, which altered 7 of 85 positions in a test run. Gemma 4 sets
    # none of these parameters.
    gc.repetition_penalty = 1.0
    gc.no_repeat_ngram_size = 0
    gc.bad_words_ids = None
    gc.suppress_tokens = None
    gc.begin_suppress_tokens = None
    gc.min_new_tokens = None
    gc.output_logits = True         # logits before the processors, as in all adapters
    gc.return_dict_in_generate = True
    return gc


def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams, attn=None):
    """Yield (step, block, logits, x, cols) for each generated token.

    In terms of the adapter contract, an autoregressive step is a denoising step that reveals
    one slot. `cols` is that slot, `logits` is [B, 1, V], and `block` equals the step, since
    every position forms its own block (`catalog.block_schedule`). `x` is the whole answer
    region, with `meta.mask_id` in slots not yet generated.

    `attn` is the left-padding mask of a batch with unequal lengths. `generate()` fills rows
    that finish early with the pad id, which `held` reads as settled. The EOS cut removes these
    slots, and `record` trims the row's T to its own answer.
    """
    B, P = prompt_ids.shape
    x = torch.full((B, P + params.gen_length), meta.mask_id, dtype=torch.long,
                   device=prompt_ids.device)
    x[:, :P] = prompt_ids

    if attn is None:
        # Pass an explicit mask. Otherwise generate() infers one from the pad id, which for
        # Qwen2.5 is also the end-of-text token.
        attn = torch.ones_like(prompt_ids)
    with torch.no_grad():
        out = model.generate(input_ids=prompt_ids, attention_mask=attn,
                             generation_config=_generation_config(model, params))

    new = out.sequences[:, P:]
    for t, logits in enumerate(out.logits):
        x[:, P + t] = new[:, t]
        yield t, t, logits[:, None], x, np.array([t])
