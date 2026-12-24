"""DiffusionGemma: multinomial diffusion through the native transformers implementation.

This adapter does not implement a sampling loop. It wraps the private method
`_denoising_step`, runs `generate()` unmodified, and yields the intermediate values. The
sampler and the stopping criteria come from the checkpoint's generation config. Generation
with and without the recorder was verified to produce the same tokens.

Three properties affect the stored format (see the paper, Section 4.1):

    no mask token       The canvas starts as uniformly random tokens. `mask_id` is set to -1,
                        which cannot occur in a canvas, so the canvas initialisation and the
                        "no mask inside the answer" assertion in record.py remain valid.
    block-diagonal      Earlier canvases are frozen in the KV cache and not recomputed. A step
                        yields logits only for the current canvas; all other columns are
                        unscored.
    no commitment       The canvas holds real tokens from the first step and does not show
                        which of them the sampler chose. `accepted_token_mask` marks the
                        tokens kept for the next step; all others are re-randomised. This mask
                        is stored as the `held` plane. It is not monotone: an accepted token
                        can be re-noised at a later step.

`generate()` blocks, and the logits of a full run are too large to buffer. It therefore runs
in a thread that passes one step at a time through a queue, as `TextIteratorStreamer` does.
"""

import copy
import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "google/diffusiongemma-26B-A4B-it"

# The model has no mask token. -1 cannot occur in a canvas and marks slots never generated.
MASK_SENTINEL = -1

# STOP_TOKEN is not defined: the generation_config names three stop ids (<eos>,
# <end_of_turn>, 50), and at least the first two occur in practice. `record.stop_ids` reads
# the list from the model, which is also what generate() uses.


@dataclass
class Meta:
    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """Decoding parameters set by this repository. All others, including the temperature
    schedule and the adaptive-stopping thresholds, come from the checkpoint's generation
    config, so `model_id` and these fields determine a trajectory.
    """

    gen_length: int = 256      # -> max_new_tokens, rounded up to whole canvases
    steps: int = 48            # -> max_denoising_steps per canvas (checkpoint default); also
                               #    the denominator of the temperature schedule
    entropy_bound: float = None  # None keeps the checkpoint's value


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    from transformers import AutoTokenizer
    from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

    dev = resolve_device(device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except Exception:
        # The checkpoint is multimodal and may provide only a processor, which contains the
        # same chat template.
        from transformers import AutoProcessor
        tokenizer = AutoProcessor.from_pretrained(model_id).tokenizer
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(dev).eval()
    return model, tokenizer, Meta(mask_id=MASK_SENTINEL,
                                  vocab_size=model.config.text_config.vocab_size,
                                  model_id=model_id)


def _generation_config(model, params: SamplingParams):
    """The checkpoint's config with the three overrides applied."""
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = params.gen_length
    gc.max_length = None            # max_new_tokens determines the number of canvases
    gc.max_denoising_steps = params.steps
    if params.entropy_bound is not None:
        gc.sampler_config = copy.deepcopy(gc.sampler_config)
        gc.sampler_config.entropy_bound = params.entropy_bound
    return gc


def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams):
    """Yield (step, canvas, logits, x, cols, held) after each denoising step.

    `canvas` takes the place of `block`: the model appends one canvas at a time and stops at
    its end-of-turn token, so the numbers of steps and canvases are outcomes of the run. `x`
    is the whole answer region, with MASK_SENTINEL in canvases not yet started. `logits` and
    `held` cover only `cols`, the current canvas; `held` is 1 where the sampler accepted the
    token and 0 where it re-noised it.

    `_denoising_step` lies outside all torch.compile regions (decoder forward, sampler and
    stopping criteria), so wrapping it does not affect compilation.
    """
    canvas_length = model.config.canvas_length
    P = prompt_ids.shape[1]
    n_canvases = -(-params.gen_length // canvas_length)      # ceil, as generate() does
    G = n_canvases * canvas_length

    x = torch.full((1, P + G), MASK_SENTINEL, dtype=torch.long, device=prompt_ids.device)
    x[:, :P] = prompt_ids

    q = queue.Queue(maxsize=1)
    DONE = object()
    original = model._denoising_step

    def hook(**kw):
        # The third output of the step is `processed_logits`, i.e. the logits after the
        # temperature schedule. The recorder stores the raw model logits, as for all other
        # adapters, so they are captured at the decoder output.
        raw = []
        decoder_forward = kw["decoder_forward"]

        def tapped(**fkw):
            out = decoder_forward(**fkw)
            raw.append(out.logits)
            return out

        out = original(**{**kw, "decoder_forward": tapped})
        # `accepted_token_mask` marks the tokens that survive into the next step. It must be
        # copied here: accept_canvas is compiled with cudagraphs, and its buffers are
        # overwritten by the next step.
        kept = kw["sampler"].accepted_token_mask.cpu().numpy().copy()
        q.put((kw["input_ids"].shape[1], out[1], raw[0], kept))
        return out

    def worker():
        try:
            model._denoising_step = hook
            with torch.no_grad():
                model.generate(input_ids=prompt_ids,
                               generation_config=_generation_config(model, params))
        except BaseException as exc:            # re-raised in the consumer below
            q.put(exc)
        finally:
            model._denoising_step = original
            q.put(DONE)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    step = 0
    while True:
        item = q.get()
        if item is DONE:
            break
        if isinstance(item, BaseException):
            raise item
        seq_len, argmax_canvas, logits, kept = item

        # Index of the current canvas: input_ids grows by one canvas whenever one finishes.
        c = (seq_len - P) // canvas_length
        cols = np.arange(c * canvas_length, (c + 1) * canvas_length)
        x[0, P + cols[0] : P + cols[-1] + 1] = argmax_canvas[0]

        yield step, c, logits, x, cols, kept[0]
        step += 1

    thread.join()
