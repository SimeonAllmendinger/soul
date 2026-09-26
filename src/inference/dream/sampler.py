"""Dream-7B: masked diffusion on a Qwen2.5 backbone, observed rather than reimplemented.

Like DiffusionGemma and unlike every other masked adapter here, this one writes no
sampling loop. `diffusion_generate` already takes two per-step callbacks, and one of them
hands over exactly what the recorder wants:

    generation_tokens_hook_func(step, x, logits)

called at `generation_utils.py:453`, *after* the step's transfer, with the canvas as it
now stands and the logits that produced it. So the loop upstream wrote is the loop that
runs, and the schedule, the `alg` ranking and the token choice are theirs in the only
sense that matters: we never re-express them.

The plane is the widest in the set. Dream keeps **no KV cache** -- every step is a forward
pass over the whole padded sequence, prompt included (`logits = self(x, attention_mask,
tok_idx).logits`) -- so every column of every step carries a distribution and the only NaN
in a Dream tensor is the EOS cut. No `cols`, no holes.

Three things about it are worth naming.

    the shift        the backbone is autoregressive, so the distribution *for* position p
                     comes out of index p-1, and upstream rolls the logits before anything
                     reads them. The hook fires after the roll, so what is stored is
                     already position-aligned. `test_logits_are_position_aligned` pins it.
    top_p            not inert at temperature zero. `sample_tokens`
                     truncates *before* the temperature branch, and under `alg='entropy'`
                     the confidence that ranks positions is the entropy of the truncated
                     distribution -- so top_p moves which position unmasks, not which
                     token lands there. The checkpoint ships `null`; we keep `null`.
    alg              the checkpoint ships `alg="origin"`, which reveals a uniformly random
                     subset per step (`torch.rand`) and so carries no confidence signal in
                     its order. `entropy`, the authors' recipe for the Instruct model, is
                     deterministic at `alg_temp=0` -- and at temperature 0 it collapses:
                     the end-of-text slots at the tail of a 512-slot canvas are the most
                     confident thing on it, get written first, and cascade left. In
                     results/dream-full-set 27.3% of answers came out empty and 82.8% two
                     words or fewer, against 0% empty for every other model; upstream
                     `diffusion_generate` does exactly the same (so not the adapter), at
                     128 slots too, and `maskgit_plus` still empties half. `origin` answered
                     every one. So `origin` it is, with the random order seeded (`_seed`).

Three transformers-5 shims, all in `_model_class`, all confirmed against 5.16.1: the rope
registry, the generation-config validator, and `inv_freq`. The last one is the silent kind
-- the model loads, the first token is plausible and nothing after it is -- so `load`
asserts it rather than trusting it.
"""

import copy
import inspect
import queue
import threading
from dataclasses import dataclass

import torch

from src.inference.backends.torch import resolve_device
# This checkpoint's remote code asks the rope registry for 'default', which the installed
# transformers does not carry, so the entry is registered before the model is built. Shared
# with the other torch adapters rather than copied, so there is one formula.
from src.inference.backends.torch import register_default_rope

DEFAULT_MODEL_ID = "Dream-org/Dream-v0-Instruct-7B"

# `<|endoftext|>`, which `generation_config.json` names, and `<|im_end|>`, which the chat
# template actually ends an assistant turn with. Both occur, so naming one would make
# every answer that ended with the other read as cut. Setting the pair cannot change what
# is generated: `_sample` has no early exit and never reads eos -- `_prepare_special_tokens`
# uses it only as a pad fallback, and `pad_token_id` is already set.
# `test_eos_pair_does_not_change_generation` is the licence for that claim.
STOP_IDS = (151643, 151645)


@dataclass
class Meta:
    mask_id: int
    vocab_size: int
    model_id: str


@dataclass
class SamplingParams:
    """`steps` is `T` exactly. Dream runs its whole budget whatever the answer does --
    `_sample` has no early exit -- so `T` is the same integer for every prompt, unlike the
    block-scheduled samplers, where the step count comes out of the run."""

    gen_length: int = 256        # -> max_new_tokens; every slot gets filled
    steps: int = 256             # -> T, one whole-sequence forward each
    temperature: float = 0.0     # greedy, so the committed token is argmax_V(Q)
    top_p: float = None          # the checkpoint's own; see the module docstring
    alg: str = "entropy"         # origin | maskgit_plus | topk_margin | entropy
    alg_temp: float = 0.0        # 0 ranks deterministically; > 0 samples the positions


def _patch_validate(cfg_cls):
    """Let `DreamGenerationConfig.validate` take the keyword transformers 5 passes it.

    `GenerationConfig.update` ends with `self.validate(user_set_attributes=set(...))`
    (5.16, `generation/configuration_utils.py`), and Dream's override is
    `validate(self, is_init=False)`. Every `diffusion_generate` call goes through
    `_prepare_generation_config` -> `update`, so without this the first one raises
    TypeError before a single forward pass.

    The replacement is a no-op because the original is one: Dream's `validate` body is
    `pass`. Nothing is being switched off.
    """
    if "user_set_attributes" in inspect.signature(cfg_cls.validate).parameters:
        return
    cfg_cls.validate = lambda self, *args, **kwargs: None


def _classes(model_id):
    """(model class, generation-config class) from the checkpoint's own remote code.

    Fetched directly rather than through AutoModel, which is what makes the rope registry
    patchable *before* the class is constructed -- `DreamRotaryEmbedding.__init__` looks
    `ROPE_INIT_FUNCTIONS[self.rope_type]` up at construction time.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    register_default_rope()
    cfg_cls = get_class_from_dynamic_module("generation_utils.DreamGenerationConfig", model_id)
    _patch_validate(cfg_cls)
    return get_class_from_dynamic_module("modeling_dream.DreamModel", model_id), cfg_cls


def _restore_rope(model):
    """Recompute `inv_freq`, which `from_pretrained` leaves as zeros.

    A failure these remote-code checkpoints share: the rotary registers `inv_freq`
    non-persistently, so it is absent from the checkpoint and transformers 5
    zero-initialises it. Every position then embeds identically and the model emits
    fluent-looking noise.

    Dream ships the fix itself -- `DreamModel.reset_rope_parameters()` walks the
    top-level rotary and every layer's -- so unlike the other two adapters there is no
    formula to repeat here. The assertion is still ours.
    """
    model.reset_rope_parameters()
    zeros = [n for n, b in model.named_buffers()
             if n.endswith("inv_freq") and not bool(b.any())]
    assert not zeros, f"inv_freq still zero after reset_rope_parameters(): {zeros}"


def load(model_id: str = DEFAULT_MODEL_ID, device=None):
    from transformers import AutoTokenizer

    dev = resolve_device(device)
    model_cls, cfg_cls = _classes(model_id)
    # trust_remote_code, like the model: this repo ships custom code, and the
    # tokenizer auto-resolution refuses to load from it otherwise -- which on a
    # compute node is a ValueError, not a prompt.
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = model_cls.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()
    _restore_rope(model)

    # Attached explicitly rather than left to `from_pretrained`. `DreamGenerationMixin` is
    # not transformers' `GenerationMixin`, so `can_generate()` is False and the model may
    # carry no `generation_config` at all -- which `record.stop_ids` would then silently
    # fall back past, and which `_generation_config` has nothing to deepcopy.
    model.generation_config = cfg_cls.from_pretrained(model_id)
    model.generation_config.eos_token_id = list(STOP_IDS)

    # `tie_word_embeddings` is false for this checkpoint, so the list-vs-mapping
    # `_tied_weights_keys` rename that bites other remote-code checkpoints never gets read here.
    # Asserted rather than assumed: a retied checkpoint would need that shim too.
    assert not model.config.tie_word_embeddings, (
        "this checkpoint ties its embeddings, so _tied_weights_keys needs the "
        "list -> mapping shim the upstream checkpoints carry"
    )
    return model, tokenizer, Meta(mask_id=int(model.config.mask_token_id),
                                  vocab_size=int(model.config.vocab_size),
                                  model_id=model_id)


def _generation_config(model, params: SamplingParams):
    """The checkpoint's config with our knobs applied, and nothing else.

    `mask_token_id` is load-bearing: `generation_config.json` ships it as `null` while
    `config.json` carries 151666, and `_sample` pads the canvas with
    `F.pad(..., value=mask_token_id)`. Left alone it is a TypeError one frame into the
    generate call.
    """
    gc = copy.deepcopy(model.generation_config)
    gc.max_new_tokens = params.gen_length
    gc.max_length = None              # max_new_tokens is what decides the canvas width
    gc.steps = params.steps
    gc.alg = params.alg
    gc.alg_temp = params.alg_temp
    gc.temperature = params.temperature
    gc.top_p = params.top_p
    gc.top_k = None
    gc.mask_token_id = int(model.config.mask_token_id)
    return gc


def _seed(prompt_ids) -> int:
    """A seed that is a function of the prompt tokens alone: the same prompt reveals its
    positions in the same order whichever job, shard or GPU records it."""
    import hashlib

    digest = hashlib.sha256(prompt_ids.detach().cpu().numpy().astype("int64").tobytes())
    return int.from_bytes(digest.digest()[:8], "little") & (2**63 - 1)


def diffusion_steps(model, prompt_ids, meta: Meta, params: SamplingParams, attn=None):
    """Yield (step, block, logits, x) after each denoising step.

    Four elements, not five: the logits cover the whole padded sequence, so `record.record`
    strips the prompt itself and scores every column. `block` is constantly 0 -- Dream has
    no blocks, and a constant is what makes `record._block_end_step` keep every step of a
    trajectory, which is right for a sampler that spends its whole budget regardless of
    when an answer settles.

    `attn` goes through untouched. `_sample` extends it over the generation region itself
    (`F.pad(..., value=1.0)`), builds the `[B, 1, N, N]` mask and derives `tok_idx` from
    the cumsum, so left padding is upstream's business and no padding helper is needed here.
    `None` stays `None`: that is the path where `_sample` sets `attention_mask = "full"`
    and SDPA is handed no mask at all, which is the same reason `be.prompt_array` returns
    `None` for an unpadded batch.

    `generate()` blocks and a run's logits are far too large to buffer, so it runs in a
    thread and hands one step at a time through a queue -- `TextIteratorStreamer`'s
    pattern, and DiffusionGemma's.
    """
    q = queue.Queue(maxsize=1)
    DONE = object()

    def hook(step, x, logits):
        # Upstream calls this once before the loop as (None, x, None) to let a caller seed
        # the canvas. That is not a step and carries no logits.
        #
        # `x` is mutated in place across steps (`x[mask_index] = ...`), so the clone is
        # load-bearing: the consumer reduces one step while the worker is already writing
        # the next, and without it every recorded canvas would be the final one.
        if step is not None:
            q.put((step, x.clone(), logits))
        return x

    def worker():
        try:
            if params.alg == "origin" or params.alg_temp:
                # A random reveal order is only reproducible if it is seeded, and seeded by
                # the prompt rather than by the batch: a resumed or resharded job regroups
                # batches, and a row's draws would then depend on its neighbours. Per-prompt
                # reproducibility therefore needs --batch-size 1, which costs Dream almost
                # nothing -- it keeps no KV cache, so a batch buys little throughput.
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
