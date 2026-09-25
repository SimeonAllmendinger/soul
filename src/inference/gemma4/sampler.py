"""Gemma 4 26B-A4B: the autoregressive model DiffusionGemma is built on, recorded as the
causal baseline its denoising trajectory is read against.

The counterpart is not a judgement call. DiffusionGemma's model card names it ("based on the
26B A4B Mixture-of-Experts Gemma 4 architecture") and benchmarks the two side by side. Their
text configs agree on every dimension -- 30 layers, 128 experts with 8 active, a 1024-token
sliding window, a 262k vocabulary -- the tokenizer files are byte-identical, and both end a
turn on the same three ids. What differs is how each was trained to decode, which is the
variable this study is about -- though the weights differ with it, and DiffusionGemma trails
Gemma 4 on every benchmark its card reports but one.

An autoregressive model is the degenerate masked sampler: a canvas of blanks, the leftmost
one decided on every step and never revisited. Read that way it goes through the format
without a branch of its own:

    one column per step   a forward pass yields the next position's distribution and no
                          other -- earlier positions sit in the KV cache, later ones have not
                          been asked about -- so step t scores column t. The plane is its own
                          diagonal, and T is the answer length.
    a ratchet             an emitted token stays, so `held` is read off the canvas as for a
                          masked model, and `commit_step` is the step a column was scored on.
                          CommitNLL is the ordinary mean token NLL here.
    no mask token         the vocabulary has none, so a slot not generated yet holds
                          `vocab_size`, the one id no logit can name. Non-negative on purpose:
                          `mask_id >= 0` is what tells the format the canvas ratchets, and a
                          negative sentinel would have it read DiffusionGemma's acceptance.

What has no counterpart is time. Every column is scored exactly once, so every normalized-time
window is a single step, and the shape and dynamics families of `src.signals.catalog` come
out None. That is the null the temporal hypothesis is tested against, not a hole in the
recording.

Decoding is upstream's, as for DiffusionGemma: `generate()` runs untouched and greedy, and
hands back each step's logits before any processor sees them (`output_logits`). Buffered
rather than streamed -- 512 steps of a 262k vocabulary are about half a gigabyte of float32
per row -- so there is no thread and no queue.

One asymmetry against DiffusionGemma, and it belongs to the chat templates. With thinking
off, Gemma 4's ends the prompt with an empty thought channel, `<|channel>thought\\n<channel|>`;
DiffusionGemma's stops just before it, and that model writes those four tokens itself as
answer positions 0-3. `record` applies each checkpoint's own template, so the two prompts
share every token up to there, and a DiffusionGemma answer carries four near-certain
positions a Gemma 4 answer does not.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"

# No STOP_TOKEN, for DiffusionGemma's reason: the generation_config names three ids and
# `record.stop_ids` reads that list off the model, which is what generate() stops on.


@dataclass
class Meta:
    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """One knob. Greedy is not a flag: the format reads a column's token back as the argmax
    at its commit step (`PosteriorTensor.final_ids`), which a sampled token need not be, and
    `record.run` refuses a trajectory where the two disagree.

    The checkpoint ships sampling defaults (temperature 1, top-k 64, top-p 0.95). Greedy
    reads none of them, and transformers says so once per process.
    """

    gen_length: int = 256      # -> max_new_tokens; DiffusionGemma's own default, so the pair
                               #    records the same ceiling when neither is given a flag


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    dev = resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # The checkpoint's own class, vision tower included, as DiffusionGemma is loaded: ~1 GB
    # of weights no text prompt reaches, against a remapping a text-only class would need.
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(dev).eval()
    vocab = model.config.text_config.vocab_size
    return model, tokenizer, Meta(mask_id=vocab, vocab_size=vocab, model_id=model_id)


def _generation_config(model, params: SamplingParams):
    """The checkpoint's config, greedy, capped at `gen_length`, and returning raw logits."""
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = params.gen_length
    gc.max_length = None            # max_new_tokens is what decides the ceiling
    gc.do_sample = False
    # Greedy is not enough to make the emitted token the raw argmax: a processor that runs in
    # greedy decoding still reshapes the scores first. Qwen2.5 ships repetition_penalty=1.05,
    # and its smoke run disagreed with its own logits at 7 of 85 positions. Gemma 4 ships
    # none of these, so its runs are unchanged.
    gc.repetition_penalty = 1.0
    gc.no_repeat_ngram_size = 0
    gc.bad_words_ids = None
    gc.suppress_tokens = None
    gc.begin_suppress_tokens = None
    gc.min_new_tokens = None
    gc.output_logits = True         # before the processors, as every adapter here records
    gc.return_dict_in_generate = True
    return gc


def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams, attn=None):
    """Yield (step, block, logits, x, cols) for each generated token.

    Named for the adapter contract, not the model: an autoregressive step is a denoising
    step that reveals one slot. `cols` is that slot, so `logits` is [B, 1, V], and `block`
    is the step itself -- every position is a block of one, open for the step that decides
    it, which is what `catalog.block_schedule` reads back. `x` is the whole answer region,
    `meta.mask_id` wherever nothing has been generated yet.

    `attn` is the left-padding mask of a ragged batch, handed to `generate()` as its own. A
    row that finishes before the rest is padded by `generate()` with the pad id, which is
    not the blank, so `held` reads those slots as settled; the EOS cut removes every one of
    them before anything is stored, and `record` trims the row's T to its own answer.
    """
    B, P = prompt_ids.shape
    x = torch.full((B, P + params.gen_length), meta.mask_id, dtype=torch.long,
                   device=prompt_ids.device)
    x[:, :P] = prompt_ids

    if attn is None:
        # An unpadded batch has nothing to mask, so say so. Left to itself generate() infers
        # the mask from the pad id, which is Qwen2.5's end-of-text token as well.
        attn = torch.ones_like(prompt_ids)
    with torch.no_grad():
        out = model.generate(input_ids=prompt_ids, attention_mask=attn,
                             generation_config=_generation_config(model, params))

    new = out.sequences[:, P:]
    for t, logits in enumerate(out.logits):
        x[:, P + t] = new[:, t]
        yield t, t, logits[:, None], x, np.array([t])
