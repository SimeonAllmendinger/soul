"""DiffusionGemma: multinomial diffusion, native in transformers, observed rather than
reimplemented.

Unlike every other adapter here this one does not write a sampling loop. `generate()` is
public, it takes the sampler and the stopping criteria from the checkpoint's own
generation config, and everything we need passes through one private method. So we wrap
that method, run `generate()` untouched, and yield what it hands us. Nothing about the
decoding policy is ours, checked against upstream by generating with
and without the recorder and comparing the tokens.

Three things the format has to bend around, all of them anticipated in the paper, Section 4.1:

    no mask token       the canvas starts as uniformly random tokens, so `mask_id` points
                        at nothing. We use -1, a sentinel that cannot occur, which keeps
                        record.py's canvas init and its "no mask inside the answer"
                        assertion meaningful.
    block-diagonal      earlier canvases are frozen in the KV cache and never recomputed,
                        so a step only ever produces logits for the canvas in flight. Those
                        are the columns we name; everywhere else nothing is scored.
    nothing settles     no mask token means no commitment, and the canvas holds real
                        tokens from step 1 on, so nothing in it says which cells the model
                        chose and which are noise. The sampler does: `accepted_token_mask`
                        is the set it keeps, everything else is re-randomised before the
                        next step, and that mask is the `held` plane. It is not monotone:
                        a position is re-noised as readily as it is kept, and an accepted
                        token can be thrown away a step later.

`generate()` blocks and the logits of a whole run are far too large to buffer, so it runs
in a thread and hands one step at a time through a queue -- the pattern
`TextIteratorStreamer` uses for the same reason.
"""

import copy
import queue
import threading
from dataclasses import dataclass

import numpy as np
import torch

from src.inference.backends.torch import resolve_device

DEFAULT_MODEL_ID = "google/diffusiongemma-26B-A4B-it"

# There is no mask token. -1 cannot occur in a canvas, so it marks "never generated"
# without colliding with a real token the way any in-vocabulary id would.
MASK_SENTINEL = -1

# No STOP_TOKEN. This checkpoint ends a turn on any of the three ids its own
# generation_config names -- <eos>, <end_of_turn>, 50 -- and both of the first two do
# occur in practice, so no single token finds every answer's end. `record.stop_ids` reads
# that list off the model instead, which is the same thing generate() stops on.


@dataclass
class Meta:
    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """The three knobs that are ours. Everything else -- the temperature schedule, both
    adaptive-stopping thresholds -- comes from the checkpoint's own generation config and
    is left alone, which is why `model_id` plus these fields still determine a trajectory.
    """

    gen_length: int = 256      # -> max_new_tokens. A ceiling in canvases, not a truncation.
    steps: int = 48            # -> max_denoising_steps, per canvas; the checkpoint's own, and
                               #    the temperature schedule's denominator, so not a free ceiling
    entropy_bound: float = None  # None keeps the checkpoint's own


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    from transformers import AutoTokenizer
    from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

    dev = resolve_device(device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except Exception:
        # The checkpoint is multimodal, so it may only ship a processor. We want the chat
        # template and nothing else, and the processor carries the same one.
        from transformers import AutoProcessor
        tokenizer = AutoProcessor.from_pretrained(model_id).tokenizer
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to(dev).eval()
    return model, tokenizer, Meta(mask_id=MASK_SENTINEL,
                                  vocab_size=model.config.text_config.vocab_size,
                                  model_id=model_id)


def _generation_config(model, params: SamplingParams):
    """The checkpoint's config with our three overrides applied, and nothing else."""
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = params.gen_length
    gc.max_length = None            # max_new_tokens is what decides the canvas count
    gc.max_denoising_steps = params.steps
    if params.entropy_bound is not None:
        gc.sampler_config = copy.deepcopy(gc.sampler_config)
        gc.sampler_config.entropy_bound = params.entropy_bound
    return gc


def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams):
    """Yield (step, canvas, logits, x, cols, held) after each denoising step.

    `canvas` takes the place of `block`: the model appends one canvas at a time and stops
    on its own end-of-turn token, so both the step count and the number of canvases come
    out of the run. `x` is the whole answer region, slots in canvases not yet started held
    at MASK_SENTINEL, and `logits` covers only `cols`, the canvas being denoised. `held`
    covers `cols` too: 1 where the sampler accepted, 0 where it re-noised instead.

    The wrapped step is `_denoising_step`, which sits outside every torch.compile region
    (only the decoder forward, the sampler and the stopping criteria are compiled), so
    wrapping it does not defeat compilation or change what runs.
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
        # The step's own third output is `processed_logits`, the decoder's logits *after*
        # the checkpoint's temperature schedule -- what the sampler acts on, not what the
        # model believes. We want the latter, like every other adapter records, so we
        # catch the decoder's output on its way to the processor.
        raw = []
        decoder_forward = kw["decoder_forward"]

        def tapped(**fkw):
            out = decoder_forward(**fkw)
            raw.append(out.logits)
            return out

        out = original(**{**kw, "decoder_forward": tapped})
        # `accepted_token_mask` is the sampler's own state, set by the acceptance it just
        # ran: the cells whose token survives into the next step. Copied here and not after
        # the hand-off -- accept_canvas is compiled with cudagraphs, which is why the step
        # clones its own outputs, and a buffer read a step later is a different step.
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

        # Which canvas is in flight: input_ids grows by one canvas each time one finishes.
        c = (seq_len - P) // canvas_length
        cols = np.arange(c * canvas_length, (c + 1) * canvas_length)
        x[0, P + cols[0] : P + cols[-1] + 1] = argmax_canvas[0]

        yield step, c, logits, x, cols, kept[0]
        step += 1

    thread.join()
