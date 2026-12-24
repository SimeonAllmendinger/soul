"""Dream-7B: masked diffusion on a Qwen2.5 backbone, recorded through upstream callbacks.

This adapter does not implement a sampling loop. `diffusion_generate` accepts a per-step
callback that provides the values the recorder needs:

    generation_tokens_hook_func(step, x, logits)

It is called after the step's transfer (`generation_utils.py:453`) with the updated canvas
and the logits that produced it. Schedule, `alg` ranking and token choice are thus upstream's.

Dream uses no KV cache: every step is a forward pass over the whole padded sequence. Every
column is therefore scored at every step, and only the EOS cut produces NaN.

Three details affect the interpretation of the recorded values:

    shift            The backbone is autoregressive, so the distribution for position p is
                     the output at index p-1. Upstream rolls the logits before calling the
                     hook, so the stored values are already aligned with positions.
    top_p            Has an effect even at temperature zero. `sample_tokens` truncates the
                     distribution before the temperature branch, and with `alg='entropy'` the
                     ranking uses the entropy of the truncated distribution. top_p thus
                     changes which position is unmasked, but not which token is written. The
                     checkpoint's value, `null`, is kept.
    alg              The checkpoint's setting, `alg="origin"`, reveals a uniformly random
                     subset per step, so the order contains no confidence signal. `entropy`,
                     which the authors recommend for the Instruct model, is deterministic at
                     `alg_temp=0` but degenerates at temperature 0: the end-of-text slots at
                     the tail of a 512-slot canvas have the highest confidence, are written
                     first, and propagate to the left. In results/dream-full-set, 27.3% of the
                     answers were empty and 82.8% had at most two words, against 0% empty
                     answers for every other model. Upstream `diffusion_generate` behaves
                     identically, also with 128 slots, and `maskgit_plus` still leaves half of
                     the answers empty. With `origin` no answer was empty. It is therefore the
                     default and was used for the recorded runs. Its random order is seeded
                     per prompt (`_seed`).

Three adjustments for transformers 5 (verified with 5.16.1) are required: the rope registry,
the generation-config validator, and `inv_freq`. An uninitialised `inv_freq` raises no error
but corrupts the output after the first token, so `load` asserts that it is set.
"""

import copy
import inspect
import queue
import threading
from dataclasses import dataclass

import torch

from src.inference.backends.torch import resolve_device
# The checkpoint's remote code looks up 'default' in the rope registry, which the installed
# transformers does not provide. The entry must be registered before the model is built.
from src.inference.backends.torch import register_default_rope

DEFAULT_MODEL_ID = "Dream-org/Dream-v0-Instruct-7B"

# `<|endoftext|>`, named in `generation_config.json`, and `<|im_end|>`, which the chat
# template uses to end an assistant turn. Both occur; with only one of them, answers ending
# in the other would be treated as cut. The setting does not affect generation: `_sample` has
# no early exit and never reads eos, and `_prepare_special_tokens` uses it only as a fallback
# for `pad_token_id`, which is set.
STOP_IDS = (151643, 151645)


@dataclass
class Meta:
    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """`steps` equals `T`. `_sample` has no early exit, so `T` is the same for every prompt,
    unlike for the block-scheduled samplers."""

    gen_length: int = 256        # -> max_new_tokens; every slot is filled
    steps: int = 256             # -> T, one whole-sequence forward pass each
    temperature: float = 0.0     # greedy: the committed token is argmax_V(Q)
    top_p: float = None          # checkpoint default; see the module docstring
    alg: str = "origin"          # origin | maskgit_plus | topk_margin | entropy
    alg_temp: float = 0.0        # 0 ranks deterministically; > 0 samples the positions


def _patch_validate(cfg_cls):
    """Make `DreamGenerationConfig.validate` accept the keyword passed by transformers 5.

    `GenerationConfig.update` calls `self.validate(user_set_attributes=set(...))` (5.16,
    `generation/configuration_utils.py`), while Dream defines `validate(self, is_init=False)`.
    Every `diffusion_generate` call reaches `update` and would raise a TypeError.

    The replacement is a no-op, as is Dream's original `validate`, whose body is `pass`.
    """
    if "user_set_attributes" in inspect.signature(cfg_cls.validate).parameters:
        return
    cfg_cls.validate = lambda self, *args, **kwargs: None


def _classes(model_id):
    """(model class, generation-config class) from the checkpoint's remote code.

    Fetched directly instead of through AutoModel, because the rope registry must be patched
    before construction: `DreamRotaryEmbedding.__init__` reads
    `ROPE_INIT_FUNCTIONS[self.rope_type]`.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    register_default_rope()
    cfg_cls = get_class_from_dynamic_module("generation_utils.DreamGenerationConfig", model_id)
    _patch_validate(cfg_cls)
    return get_class_from_dynamic_module("modeling_dream.DreamModel", model_id), cfg_cls


def _restore_rope(model):
    """Recompute `inv_freq`, which `from_pretrained` leaves at zero.

    The rotary embedding registers `inv_freq` as non-persistent, so it is absent from the
    checkpoint and transformers 5 initialises it to zero. All positions then share the same
    embedding and the output is meaningless, without an error being raised.

    `DreamModel.reset_rope_parameters()` recomputes the top-level rotary and those of all
    layers. The assertion verifies the result.
    """
    model.reset_rope_parameters()
    zeros = [n for n, b in model.named_buffers()
             if n.endswith("inv_freq") and not bool(b.any())]
    assert not zeros, f"inv_freq still zero after reset_rope_parameters(): {zeros}"


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    from transformers import AutoTokenizer

    dev = resolve_device(device)
    model_cls, cfg_cls = _classes(model_id)
    # The repository contains custom code; without trust_remote_code the tokenizer
    # auto-resolution raises a ValueError in non-interactive jobs.
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = model_cls.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()
    _restore_rope(model)

    # Set explicitly: `DreamGenerationMixin` is not transformers' `GenerationMixin`, so
    # `can_generate()` is False and the model may have no `generation_config`. Both
    # `record.stop_ids` and `_generation_config` read it.
    model.generation_config = cfg_cls.from_pretrained(model_id)
    model.generation_config.eos_token_id = list(STOP_IDS)

    # `tie_word_embeddings` is false for this checkpoint, so `_tied_weights_keys` is not read
    # and needs no conversion from list to mapping. A checkpoint with tied embeddings would.
    assert not model.config.tie_word_embeddings, (
        "this checkpoint ties its embeddings, so _tied_weights_keys needs the "
        "list -> mapping shim the upstream checkpoints carry"
    )
    return model, tokenizer, Meta(mask_id=int(model.config.mask_token_id),
                                  vocab_size=int(model.config.vocab_size),
                                  model_id=model_id)


def _generation_config(model, params: SamplingParams):
    """The checkpoint's config with the sampling parameters applied.

    `mask_token_id` must be set: it is `null` in `generation_config.json` but 151666 in
    `config.json`, and `_sample` pads the canvas with `F.pad(..., value=mask_token_id)`,
    which fails with a TypeError on None.
    """
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = params.gen_length
    gc.max_length = None              # max_new_tokens determines the canvas width
    gc.steps = params.steps
    gc.alg = params.alg
    gc.alg_temp = params.alg_temp
    gc.temperature = params.temperature
    gc.top_p = params.top_p
    gc.top_k = None
    gc.mask_token_id = int(model.config.mask_token_id)
    return gc


def _seed(prompt_ids) -> int:
    """A seed derived from the prompt tokens alone, so the reveal order of a prompt does not
    depend on the job, shard or GPU."""
    import hashlib

    digest = hashlib.sha256(prompt_ids.detach().cpu().numpy().astype("int64").tobytes())
    return int.from_bytes(digest.digest()[:8], "little") & (2**63 - 1)


def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams, attn=None):
    """Yield (step, block, logits, x) after each denoising step.

    The logits cover the whole padded sequence, so no `cols` are yielded; `record.record`
    strips the prompt and scores every column. `block` is always 0, because Dream has no
    blocks. `record._block_end_step` therefore keeps all steps of a trajectory, which matches a
    sampler that always spends its full step budget.

    `attn` is passed on unchanged. `_sample` extends it over the generated region, builds the
    `[B, 1, N, N]` mask and derives `tok_idx` from its cumulative sum. For `None`, `_sample`
    sets `attention_mask = "full"` and SDPA receives no mask, which is why `be.prompt_array`
    returns `None` for an unpadded batch.

    `diffusion_generate` blocks, and the logits of a full run are too large to buffer. It
    therefore runs in a thread that passes one step at a time through a queue.
    """
    q = queue.Queue(maxsize=1)
    DONE = object()

    def hook(step, x, logits):
        # Upstream calls the hook once before the loop as (None, x, None), so that a caller
        # can initialise the canvas. This call is not a step and has no logits.
        #
        # `x` is modified in place across steps (`x[mask_index] = ...`) while the consumer
        # still processes the previous one, so it must be cloned.
        if step is not None:
            q.put((step, x.clone(), logits))
        return x

    def worker():
        try:
            if params.alg == "origin" or params.alg_temp:
                # Seeded by the prompt, so that a random reveal order is reproducible. In a
                # batch, the draws of a row would depend on its neighbours, and resumed or
                # resharded jobs group batches differently. Reproducibility per prompt
                # therefore requires --batch-size 1. The loss in throughput is small, since
                # Dream uses no KV cache.
                torch.manual_seed(_seed(prompt_ids))
            with torch.no_grad():
                model.diffusion_generate(
                    inputs=prompt_ids,
                    attention_mask=attn,
                    generation_config=_generation_config(model, params),
                    generation_tokens_hook_func=hook,
                )
        except BaseException as exc:            # re-raised in the consumer below
            q.put(exc)
        finally:
            q.put(DONE)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    while True:
        item = q.get()
        if item is DONE:
            break
        if isinstance(item, BaseException):
            raise item
        step, x, logits = item
        yield step, 0, logits, x

    thread.join()
