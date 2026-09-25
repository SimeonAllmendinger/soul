"""Stage A: run the model once per prompt and record the denoising trajectory.

Everything here needs the generating dLLM's weights resident. That is the whole
criterion for what belongs in this stage -- including MCNLL, which looks like plain
arithmetic but needs a fresh batch of forward passes over re-masked answers.

Written against the adapter contract, not against any one sampler:

    load(model_id)                            -> (model, tokenizer, meta)
    diffusion_steps(model, prompt_ids, meta, params) -> yields (step, block, logits, x)
    SamplingParams                            -> the adapter's own dataclass

so a new model means a new module plus one SAMPLERS entry, and nothing here changes.

An adapter that can record several prompts in one forward pass says `BATCHED = True` and
may accept a fifth argument, `attn`, the left-padding mask from `be.prompt_array`. Positive
declaration on purpose: a sampler that says nothing is run one prompt at a time, which is
the answer that is never wrong. `run` refuses a larger batch for anything else before it
loads a model.

In practice that mask is always `None`, because `batch_grid` puts only prompts of one exact
tokenised length in a batch and there is nothing to pad. Two samplers can batch *only* on
that condition -- `nemotron` attends its own padding without saying so, `llada21` aligns its
blocks to absolute positions -- and it buys the rest of them something as well: passing a
mask at all moves a model onto a different attention kernel, so without it a batched row
runs the arithmetic a solo row runs.
"""

import hashlib
import importlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from pathlib import Path

import numpy as np

from src.common.io import read_jsonl
from src.inference import backends, posterior

SAMPLERS = {
    # The four diffusion LMs of the paper, and the three causal LMs they are matched with.
    "diffusiongemma": "src.inference.diffusiongemma",
    "dream": "src.inference.dream",
    "nemotron": "src.inference.nemotron",
    "llada21": "src.inference.llada21",
    "gemma4": "src.inference.gemma4",
    "qwen25": "src.inference.qwen25",
    "ministral3": "src.inference.ministral3",
}

# Defined with the format it describes; re-exported so callers can keep asking record.
RECORD_SCHEMA = posterior.RECORD_SCHEMA


class StaleTrajectories(RuntimeError):
    """Recorded trajectories that no longer match the code or the decoding flags."""


class MissingPrompts(RuntimeError):
    """The labeled prompt set has not been built, or holds nothing yet."""


class Disagreement(AssertionError):
    """`replay` did not reproduce the canvas the sampler produced.

    Raised in place of a bare assert so the evidence survives the crash. The count alone
    says a column is wrong and nothing about which one or why, and the trajectory is
    normally dropped on the way out, so every diagnosis otherwise costs another run of the
    model plus a guess. This writes the row as it stood to `<out_dir>/failed/<id>.npz` and
    names the file, alongside the canvas the sampler really ended on and the ids `replay`
    derived from the planes -- the two things whose difference is the bug.

    Rare and real: it fired once in eleven prompts on a batched LLaDA2.1 run, one column of
    128, and never at batch one. Whatever explains that is in this file.
    """

    def __init__(self, prompt_id, derived, canvas, content_len, arrays, out_dir, tensor):
        wrong = np.flatnonzero(derived != canvas[:content_len])
        dest = Path(out_dir) / "failed" / f"{slug(prompt_id)}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest,
            # the disagreement itself
            derived=derived, canvas=canvas[:content_len], wrong=wrong,
            # the planes it was derived from, untrimmed by the EOS cut's saving
            **{k: v for k, v in arrays.items() if isinstance(v, np.ndarray)},
            content_len=content_len, prompt_id=prompt_id, mask_id=tensor.mask_id,
        )
        super().__init__(
            f"{prompt_id}: {len(wrong)} of {content_len} positions disagree with the canvas "
            f"the sampler produced, so final_ids cannot stand in for it.\n"
            f"  columns {wrong[:8].tolist()}{' ...' if len(wrong) > 8 else ''}\n"
            f"  replay says {derived[wrong[:8]].tolist()}, the canvas says "
            f"{canvas[wrong[:8]].tolist()}\n"
            f"  T={tensor.T} steps, written to {dest} for offline reading"
        )


def decoding_key(model_id, params):
    """Short digest of everything that determines a trajectory's *contents*."""
    payload = json.dumps(
        {"model_id": model_id, "sampling": vars(params)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _vintage(path):
    """(record_schema, decoding_key, seconds, mask_id) of a recorded trajectory.

    Reads four scalars, not the arrays: np.load is lazy, so classifying a whole run is
    cheap enough to do before the model is loaded.
    """
    try:
        with np.load(path, allow_pickle=False) as d:
            schema = int(d["record_schema"]) if "record_schema" in d else None
            key = str(d["decoding_key"]) if "decoding_key" in d else None
            secs = float(d["seconds"]) if "seconds" in d else None
        return schema, key, secs
    except Exception:
        return None, None, None


def classify(prompts, traj_dir, key):
    """Split prompts into (current, stale, missing). `stale` rows carry a reason."""
    current, stale, missing, seconds = [], [], [], []
    for row in prompts:
        path = traj_dir / f"{slug(row['id'])}.npz"
        if not path.exists():
            missing.append(row)
            continue
        schema, existing_key, secs = _vintage(path)
        if secs:
            seconds.append(secs)
        if schema is None:
            stale.append((row, "no record_schema"))
        elif schema != RECORD_SCHEMA:
            stale.append((row, f"schema {schema} -> {RECORD_SCHEMA}"))
        elif existing_key != key:
            stale.append((row, f"decoding {existing_key} -> {key}"))
        else:
            current.append(row)
    return current, stale, missing, seconds


def adapter(name: str):
    try:
        return importlib.import_module(SAMPLERS[name])
    except KeyError:
        raise ValueError(f"unknown sampler {name!r}; known: {sorted(SAMPLERS)}") from None


def stop_ids(mod, tokenizer, model=None):
    """The tokens that end an answer, for this adapter. Always a set: a model may name
    several, and `generate()` stops on whichever arrives first.

    Three sources, most specific first:

      * `STOP_TOKEN` on the adapter, for a sampler whose own loop stops on a token it
        names -- fastdllm's `<|im_end|>`. Declared as a name, so it is resolved here.
      * the model's `generation_config.eos_token_id`, which is what upstream `generate()`
        itself stops on. DiffusionGemma names three.
      * the tokenizer's eos, for an adapter carrying neither (llada, illada).

    Guessing wrong is not harmless: `content_len` then runs past the answer and the
    "mask token inside the answer" assertion in `run` fires for what is really a
    stop-token mismatch.
    """
    token = getattr(mod, "STOP_TOKEN", None)
    if token is not None:
        tid = tokenizer.convert_tokens_to_ids(token)
        # An unknown name does not come back as None. `convert_tokens_to_ids` answers it
        # with the *unknown* token's own id, so a STOP_TOKEN this tokenizer has never
        # heard of arrives as a plausible integer that no canvas will ever contain.
        # Comparing against unk is the only thing that catches it.
        unk = getattr(tokenizer, "unk_token_id", None)
        if tid is None or (tid == unk and token != getattr(tokenizer, "unk_token", None)):
            raise ValueError(
                f"{mod.__name__} declares STOP_TOKEN {token!r}, which this tokenizer does "
                f"not have: it resolves to {tid}, the unknown-token id."
            )
        return frozenset({int(tid)})

    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    if not isinstance(eos, (list, tuple, set, frozenset)):
        eos = [eos]
    return frozenset(int(i) for i in eos)


def backend_for(mod):
    """The backend an adapter asks for. Anything that stays quiet gets MLX, which is what
    LLaDA has always used."""
    return backends.load(getattr(mod, "BACKEND", "mlx"))


def load_prompts(path, take=None):
    """Read the benchmark (`data/soul.jsonl`), one row per prompt.

    Only `id` and `prompt` are used here. The labels are joined onto the signals by id in
    `features.run`, so a trajectory never freezes a label into itself.
    """
    path = Path(path)
    if not path.exists():
        raise MissingPrompts(f"{path} does not exist; the benchmark ships as data/soul.jsonl")

    rows = []
    for n, row in read_jsonl(path):
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{n} is not a JSON object")
        missing = {"id", "prompt"} - row.keys()
        if missing:
            raise ValueError(f"{path}:{n} missing required field(s) {sorted(missing)}")
        rows.append(row)

    if not rows:
        raise MissingPrompts(
            f"{path} is empty: nothing has cleared adjudication yet. "
            ""
        )

    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate prompt ids")
    return rows[:take] if take else rows


def slug(prompt_id):
    """Filename-safe form of a pool id.

    Stage 2 ids look like `ambigqa/train/-1234567890`; the slashes would otherwise
    create directories. The true id is stored inside the npz, so this is only a key.
    """
    return re.sub(r"[^A-Za-z0-9._-]", "_", prompt_id)


def _chat_ids(tokenizer, prompt):
    """Prompt token ids, however the tokenizer prefers to hand them over.

    mlx_lm wraps its tokenizer and returns a plain list; raw transformers returns a
    BatchEncoding. Normalising here keeps every adapter free of the difference.
    """
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )
    ids = out["input_ids"] if not isinstance(out, (list, tuple)) else out
    if ids and isinstance(ids[0], (list, tuple)):     # some templates batch by default
        ids = ids[0]
    return list(ids)


def answer_end(canvas, end_ids, width):
    """First stop token in one canvas, or `width` if it holds none.

    Used once, on the final canvas, to fix `content_len` and with it the EOS cut. It is not
    recorded per step: `argmax_id` is the canvas at any step, so the whole length-revision
    trace reads back out of the distributions -- lossy only where the cut removed the
    evidence, which is a consequence of the cut and not a thing to paper over.
    """
    hit = np.flatnonzero(np.isin(canvas, list(end_ids))) if end_ids else np.empty(0, int)
    return int(hit[0]) if len(hit) else width


def held_plane(canvas, held, mask_id, G):
    """[T, G] bool: 1 where a cell carries its token into the next step.

    Two shapes of sampler, one meaning. Where the model has a mask token, a cell carries a
    token the moment its slot stops holding a mask, and it carries it for good -- so the
    canvas after each step is the plane. Where it has none -- DiffusionGemma -- every cell
    always holds some token and most of them are noise; what carries over is what the
    sampler accepted, nothing in the canvas says which, and the adapter hands that mask
    over per step instead.

    Stored rather than derived. Every position inside the block in flight is now scored on
    every step it is in flight, so the shape of the scored set no longer says when a
    column stopped moving; this plane is the only place that fact survives.
    """
    if mask_id >= 0:
        return np.stack([c != mask_id for c in canvas])
    return np.stack(held).astype(bool)


def _block_end_step(blocks, t):
    """One past the last step of the block that step `t` fell in.

    A row is finished the moment its last blank inside the cut is filled, but the block
    that happened in goes on being denoised to its end, and those steps are the row's --
    a solo run would have spent them identically. Only whole blocks after it are the
    batch's doing.
    """
    return len(blocks) - blocks[::-1].index(blocks[t])


def record(be, steps_module, model, prompt_ids, meta, params, end_ids=(), attn=None):
    """Drain the sampler and reduce each step into the posterior tensor.

    Returns `(rows, canvas)`: one `arrays` dict per row of the batch, and the full
    [T, B, G] plane of what the sampler had on its canvas after each step. The canvas is
    *not* stored -- `PosteriorTensor.final_ids` derives what survives of it from `held` and
    `argmax_id` -- but `run` needs it to decode the answer, and the assertion there is what
    keeps that derivation honest.

    One code path, whatever the batch size. Batch one is the degenerate case rather than a
    branch of its own: every invariant below -- the block window, the EOS cut, the per-row
    trim -- would otherwise exist twice and drift, and the drift is silent, because a wrong
    `content_len` still produces a file that loads.

    `attn` is the padding mask from `be.prompt_array`, forwarded to samplers that accept
    one. It is `None` whenever no row was padded, which is always so at batch one.

    Every column a step had logits for is scored: four full-vocabulary numbers per position
    per step, which is the whole of what the format keeps. Nothing is dropped for being
    outside the block in flight -- a block already closed holds the model's reading of
    positions it has no choice left at, a block not yet opened holds its prior over a
    region it has not been asked about, and both are the data this stage exists to keep.
    What the model never computed is the only thing NaN marks: the blocks a variable-length
    sampler has not appended yet, and the prefix DiffusionGemma has frozen into its cache.

    Then the EOS cut. Nothing is kept past the answer's end, the stop token itself
    included -- that is the one position where the decision to stop is visible, so the cut
    is `p > content_len` and not `>=`. It happens here rather than online because
    `content_len` is not known until the trajectory is over.

    Nothing about the sampler's schedule is recorded. The block a step was denoising is
    that run's decoding policy, which `manifest.json` already states once, and which every
    reader recovers the same way it always could -- `t // steps_per_block`, the block width
    off the same file. It is not a plane, and it never was.

    A sampler yields `(step, block, logits, x)`, and may add a fifth element: the
    ascending gen-region positions its logits actually cover. A sampler that grows its
    canvas, or caches what it has decoded, does not produce logits for the whole width, so
    the rest of that step's plane holds nothing. Those positions get NaN statistics, which
    says "not computed" rather than inventing a distribution for them.

    A sixth element is which of those columns the step kept. Only a sampler whose canvas
    holds no masks has to say: everywhere else the canvas itself says it, and `held_plane`
    reads it off there.

    Framework-specific work lives in `be`, a module from src.inference.backends, so this
    loop is the same for MLX and torch.
    """
    P = prompt_ids.shape[1]
    mask_id = int(meta.mask_id)

    G = None
    canvas, windows, held, blocks = [], [], [], []
    plane_steps = []

    # Only a sampler that can batch accepts the mask, and only a batch that padded has one
    # to give. Everything else keeps the four-argument call it has always had.
    kw = {"attn": attn} if attn is not None else {}

    for _t, item in enumerate(
            steps_module.diffusion_steps(model, prompt_ids, meta, params, **kw)):
        _step, block, logits, x = item[:4]
        supplied = item[4] if len(item) > 4 else None
        kept = item[5] if len(item) > 5 else None
        xg = be.gen_state(x, P)

        if G is None:
            # The canvas width is a property of this trajectory, not of the flags: a
            # sampler that aligns its blocks generates a few slots more than gen_length.
            # Read off the shape, which is host metadata and costs no synchronisation.
            G = xg.shape[-1]
        cols = np.arange(G) if supplied is None else supplied

        # A sampler that names its own columns hands over logits already stripped of the
        # prompt; one that does not yields the whole sequence, prompt included.
        plane_steps.append(be.reduce_step(logits, 0 if supplied is not None else P))
        # Everything the step produced logits for is kept: the block in flight, every block
        # already closed, and -- where the sampler runs the whole canvas every pass -- the
        # blocks ahead of it too. `cols` is the only window, and it is the model's own. A
        # column outside it had no forward pass behind it, which is the one thing NaN is
        # here to say; a column the sampler merely was not deciding at is a distribution
        # like any other, and the block schedule in `manifest.json` says which is which.
        blocks.append(block)
        windows.append(cols)

        if kept is not None:
            # [B, G]. DiffusionGemma hands over one row, being batch-one by construction;
            # LLaDA2.1 hands over the whole batch, so both shapes arrive here.
            k = np.atleast_2d(np.asarray(kept))
            full = np.zeros((k.shape[0], G), dtype=bool)
            full[:, cols] = k
            held.append(full)

        canvas.append(xg)

    # The single crossing. Everything above stayed on whatever device the model is on.
    planes_host = be.to_host(plane_steps)       # [T, 4, B, G]
    canvas = be.to_host(canvas)                 # [T, B, G]

    # `wrote` carries a row per batch row, or one row standing for the batch -- which is
    # only DiffusionGemma, batch-one by construction.
    wrote = np.stack(held) if held else None        # [T, rows, G]
    assert wrote is None or wrote.shape[1] in (1, canvas.shape[1]), (
        f"{steps_module.__name__} wrote a plane of {wrote.shape[1]} rows at batch "
        f"{canvas.shape[1]}"
    )

    out = []
    for b in range(canvas.shape[1]):
        arrays = {}
        for k, name in enumerate(posterior.PosteriorTensor.PLANES):
            blank, dtype = (-1, np.int32) if name == "argmax_id" else (np.nan, np.float32)
            plane = np.full((len(windows), G), blank, dtype=dtype)
            for t, cols in enumerate(windows):
                plane[t, cols] = planes_host[t, k, b][:len(cols)]
            arrays[name] = plane

        # What the sampler wrote, per step, where it says so. The only way to know for a
        # sampler that rewrites what it wrote: its own rule turns on a confidence it
        # computes in the logits' dtype, while `max_prob` is stored in float32 for the
        # entropy's sake, and the two fall on opposite sides of the threshold often enough
        # to matter -- results/llada21-repro3, column 39 at 0.501 against 0.500. Replaying
        # the rule from the stored number cannot agree with a decision made on another.
        #
        # Derived where the sampler stays quiet: a canvas that ratchets writes a column
        # exactly once, on the step it stops being blank, and `held` already says when.
        row = None if wrote is None else wrote[:, 0 if wrote.shape[1] == 1 else b]
        arrays["held"] = held_plane(canvas[:, b], list(row) if row is not None else [],
                                    mask_id, G)
        # The mask token is what splits the two meanings a supplied plane can carry.
        # Without one -- DiffusionGemma -- the adapter is saying which cells it *accepted*,
        # which is this sampler's `held` and nothing more; its canvas never says so itself.
        # With one, the canvas already gives `held`, and what the adapter adds is the fact
        # the canvas cannot give back: which cells it *wrote* on this step.
        if row is not None and mask_id >= 0:
            arrays["wrote"] = row.copy()

        # The EOS cut, applied to every plane alike so "was this scored" stays one fact.
        content_len = answer_end(canvas[-1, b], end_ids, G) if len(canvas) else 0
        for name in arrays:
            arrays[name][:, content_len + 1:] = -1 if name == "argmax_id" else (
                False if name == "held" else np.nan)

        # Per-row T. A variable-length sampler runs the whole batch until its last row is
        # done, so a row that finished early carries trailing steps it would never have
        # run alone -- and they are not harmless: the canvas keeps growing underneath it,
        # so those steps score its settled columns against context a solo run never had.
        #
        # The scored set no longer marks them, now that a step keeps every column it had
        # logits for. The canvas does. A masked sampler is done with a row once nothing
        # inside the cut is a mask any more, and `held` is exactly that; the block it
        # happened in still runs to its end, as it did when the window was doing this.
        # Where there is no mask token the canvas never says "done" -- DiffusionGemma
        # re-noises as readily as it keeps -- and it never batches either, so the scored
        # set answers there as before.
        # A sampler that rewrites what it wrote needs the tighter cut, because `held` says
        # nothing about it: such a row is finished when its refinement budget runs out, and
        # that can happen while it still wants to rewrite a slot. The write is refused, the
        # planes record the want anyway, and `replay` -- which has only the want to go on --
        # puts a token there the sampler never wrote. Alone the loop leaves the block the
        # moment the row is done, so the refusal is never recorded; in a batch the row sits
        # through its neighbours' steps and every refusal is.
        #
        # results/llada21-repro caught one: column 122 wavering between two tokens, the
        # last step wanting the other one at confidence 0.501 against a threshold of 0.500,
        # refused because the row was frozen. One column of 128.
        #
        # So the canvas answers here too, and more plainly: the last step that changed this
        # row is the last step that belongs to it.
        if getattr(params, "editing_threshold", None) is not None:
            changed = np.flatnonzero((canvas[1:, b] != canvas[:-1, b]).any(1))
            # Step 0 wrote, whatever came after, so a row that never changed again keeps it.
            T = int(changed[-1]) + 2 if len(changed) else 1
        elif mask_id >= 0:
            done = np.flatnonzero(arrays["held"][:, :content_len + 1].all(1))
            # A row that never settles everywhere -- no stop token and a canvas still
            # holding blanks at the ceiling -- did run every step, so it keeps them all.
            T = _block_end_step(blocks, int(done[0])) if len(done) else len(blocks)
        else:
            live = np.flatnonzero(np.isfinite(arrays["entropy"]).any(1))
            T = int(live[-1]) + 1 if len(live) else 0
        for name in arrays:
            arrays[name] = arrays[name][:T]

        arrays["content_len"] = content_len
        arrays["stop_ids"] = np.array(sorted(end_ids), dtype=np.int32)
        # The block clock: how many columns each step had logits for, before the EOS cut
        # takes the tail away. Recorded because it cannot be recovered afterwards -- the cut
        # is what destroys it -- and `replay` needs it to tell a block in flight from one
        # that closed. Written for every sampler: it costs T int32s against planes of T*P
        # floats, and a sampler that ratchets simply never asks.
        arrays["coverage"] = np.array([len(w) for w in windows[:T]], dtype=np.int32)
        out.append(arrays)

    return out, canvas


def _framework_versions():
    """Whatever of mlx, mlx_lm and torch is installed. A CUDA box has no mlx at all."""
    out = {}
    for name in ("mlx", "mlx_lm", "torch"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            pass
    return out


def manifest(cfg, meta, params, key):
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except Exception:
        sha = None
    return {
        "run_id": None,
        "model_id": meta.model_id,
        "sampler": cfg["sampler"],
        "created": datetime.now(timezone.utc).isoformat(),
        "git_sha": sha,
        "versions": {"python": sys.version.split()[0], **_framework_versions()},
        "config": cfg,
        "sampling": vars(params),
        "vocab_size": meta.vocab_size,
        "mask_id": meta.mask_id,
        "record_schema": RECORD_SCHEMA,
        "decoding_key": key,
    }


def shard_spec(text):
    """Parse `I/N` into a 1-based (index, count). Raises ValueError on anything else.

    Lives here rather than in the CLI so a library caller gets the same validation, and
    so `I/N` is spelled once.
    """
    try:
        i, n = (int(part) for part in str(text).split("/", 1))
    except ValueError:
        raise ValueError(f"shard {text!r} is not I/N, e.g. 3/8") from None
    if n < 1 or not 1 <= i <= n:
        raise ValueError(f"shard {text!r}: need 1 <= I <= N and N >= 1")
    return i, n


def batch_grid(lengths, batch_size, shard=None):
    """Prompt ids grouped into batches that need no padding. `shard` takes the Ith of N.

    `lengths` is `{prompt_id: prompt token length}`. Every batch holds exactly one length,
    so `be.prompt_array` never pads and the attention mask it returns is always `None` --
    which is what lets a sampler that cannot thread a padding mask batch at all, and what
    keeps every other sampler on the same attention kernel a solo run uses.

    A group of n is cut into `ceil(n / batch_size)` near-equal batches rather than greedily
    into full ones plus a remainder: a group of 17 at batch 16 becomes 9+8, not 16+1. Both
    cuts cost the same number of forward passes, but the greedy one manufactures solo runs
    the data does not require. What is left after the even cut is the floor -- on the 5336
    prompt pool, the 14 questions whose tokenised length nobody else shares.

    `shard` strides the batch list, where it used to stride the prompt list. That is the
    whole point: a stride over prompts scatters each length group across the N jobs and
    leaves none of them enough same-length rows to fill a batch.

    Built from the whole prompt set, never from what is still missing. Two jobs that start
    minutes apart see different work left over, so a grid built from the remainder would
    differ between them and the shards would overlap or skip. The caller drops the rows it
    has already recorded *after* the grid is cut, which shrinks a batch but cannot make it
    ragged.
    """
    groups = {}
    for prompt_id, n in lengths.items():
        groups.setdefault(n, []).append(prompt_id)

    grid = []
    for n in sorted(groups):
        ids = groups[n]
        k = -(-len(ids) // batch_size)                    # ceil
        q, r = divmod(len(ids), k)
        at = 0
        for b in range(k):
            width = q + 1 if b < r else q
            grid.append(ids[at : at + width])
            at += width
    if shard:
        i, n = shard
        grid = grid[i - 1 :: n]
    return grid


def plan(prompts_path, out_dir, *, model_id, sampler="diffusiongemma", sampling=None,
         take=None):
    """What a run would do, without loading anything. Backs both `status` and the
    refusal in `run`.

    `take` is the first N prompts of the benchmark.

    No `shard` here, deliberately. A shard is a slice of the *batch* grid now, and that
    grid is cut from tokenised lengths -- which needs the tokenizer this function exists
    not to load. So sharding lives in `run`, after the model is up, and the classification
    below covers the whole prompt set: every shard of a run shares one directory and one
    `manifest.json`, so "are these trajectories current" was never really a question about
    a slice.
    """
    mod = adapter(sampler)
    params = mod.SamplingParams(**(sampling or {}))
    key = decoding_key(model_id, params)
    prompts = load_prompts(prompts_path, take)
    traj_dir = Path(out_dir) / "traj"
    return (params, key, prompts) + classify(prompts, traj_dir, key)


def describe(stale, seconds):
    """Why the stale ones are stale, and what redoing them costs."""
    reasons = Counter(reason for _, reason in stale)
    lines = [f"  {n:4d}  {reason}" for reason, n in reasons.most_common()]
    if seconds:
        est = median(seconds) * len(stale)
        lines.append(f"  ~{est / 60:.0f} min to re-record, from {len(seconds)} recorded timings")
    return "\n".join(lines)


def run(prompts_path, out_dir, *, model_id, sampler="diffusiongemma", sampling=None,
        take=None, redo=None, device=None, batch_size=1, shard=None):
    """Generate and record one trajectory per prompt.

    Resumable: a prompt already recorded under this schema and these decoding flags is
    skipped. Anything recorded under different ones is *stale*, and the run refuses
    rather than silently mixing two vintages in one directory -- pass redo="stale" to
    re-record those, or redo="all" to re-record everything.

    `shard` is `(I, N)`: record the Ith of N disjoint slices of the batch grid, so N jobs
    can fill one run directory in parallel. A slice of the grid and not of the prompts --
    see `batch_grid`, which is where the two orders differ and why it matters.
    """
    params, key, prompts, current, stale, missing, seconds = plan(
        prompts_path, out_dir, model_id=model_id, sampler=sampler, sampling=sampling,
        take=take,
    )
    mod = adapter(sampler)

    # Positive declaration, so a sampler added later refuses by default rather than
    # silently claiming a capability nobody checked. Here rather than in the CLI, so a
    # library caller is told too, and before any weights are loaded.
    if batch_size > 1 and not getattr(mod, "BATCHED", False):
        raise ValueError(
            f"{sampler} cannot record more than one prompt at a time; --batch-size must "
            f"be 1. Batched samplers: "
            f"{sorted(n for n in SAMPLERS if getattr(adapter(n), 'BATCHED', False))}"
        )

    if stale and redo is None:
        raise StaleTrajectories(
            f"{len(stale)} of {len(prompts)} trajectories in {out_dir} do not match this "
            f"code or these flags:\n" + describe(stale, seconds) +
            "\n\nRe-record them with --redo, or everything with --redo all. "
            "Nothing was loaded."
        )

    todo = list(missing) + ([row for row, _ in stale] if redo else [])
    if redo == "all":
        todo = list(prompts)
    todo_ids = {row["id"] for row in todo}
    if not todo:
        print(f"all {len(prompts)} trajectories are current -> {out_dir}")
        return

    out_dir = Path(out_dir)
    traj_dir = out_dir / "traj"
    traj_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} to record ({len(missing)} missing, "
          f"{len(stale) if redo else 0} stale), {len(prompts) - len(todo)} current", flush=True)

    be = backend_for(mod)
    t0 = time.perf_counter()
    model, tokenizer, meta = mod.load(model_id, device=device)
    end_ids = stop_ids(mod, tokenizer, model)
    be.prepare(model)
    print(f"loaded {meta.model_id} in {time.perf_counter() - t0:.1f}s "
          f"({be.mem_gb():.2f} GB)", flush=True)

    # `take` belongs here as much as the decoding flags do: without it the
    # manifest names a 29k-item pool and cannot say which of it this run covers.
    # `batch_size` sits here and deliberately not in `decoding_key`: it is an execution
    # knob, not decoding policy, so changing it must not mark a directory of trajectories
    # stale. It is recorded because `seconds` is amortised over it and is otherwise not
    # interpretable after the fact.
    # `shards` is the count, deliberately not which one. Every shard of a run then writes
    # a byte-identical manifest, so N jobs sharing a directory cannot leave it describing
    # whichever of them happened to finish last. Which shard produced a given trajectory
    # is a property of the job, not of the run, and nothing downstream asks.
    cfg = {
        "prompts": str(prompts_path), "take": take,
        "sampler": sampler, "sampling": vars(params), "batch_size": batch_size,
        "shards": shard[1] if shard else None,
    }
    # The manifest describes trajectories that all share this key, which the refusal
    # above is what guarantees -- otherwise it would describe only some of the files.
    (out_dir / "manifest.json").write_text(json.dumps(manifest(cfg, meta, params, key), indent=2))

    # Tokenised once, up front, so the batches can be formed by length -- and the whole
    # prompt set is tokenised, not just what is left to do. The grid has to be a function
    # of the data alone: two shards that start minutes apart see different work remaining,
    # and a grid cut from the remainder would differ between them, so the same prompt could
    # land in two jobs or in none. Cut from `prompts`, the grid is the same list in every
    # job, and each one keeps the batches its shard names.
    chats = {row["id"]: _chat_ids(tokenizer, row["prompt"]) for row in prompts}
    by_id = {row["id"]: row for row in prompts}

    # Dropping the rows already recorded shrinks a batch; it cannot make it ragged, because
    # every row in it had the same length to begin with.
    grid = [[by_id[i] for i in b if i in todo_ids]
            for b in batch_grid({i: len(c) for i, c in chats.items()}, batch_size, shard)]
    grid = [b for b in grid if b]

    queued = sum(len(b) for b in grid)
    where = f"shard {shard[0]}/{shard[1]}: " if shard else ""
    print(f"{where}{queued} prompts in {len(grid)} batches", flush=True)

    # Padding must not be spelled with the mask token. `held_plane` reads a mask as "still
    # being decided", and `illada`'s eligibility test spans the whole sequence, so a
    # mask-id pad would be a live candidate for revealing. Nothing pads any more -- the
    # grid sees to that -- but the pad id still reaches `prompt_array`, and a batch that
    # somehow arrived ragged must not fail quietly.
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = sorted(end_ids)[0]
    assert pad_id != meta.mask_id, (
        f"the pad token and the mask token are both {pad_id}; padding would read as an "
        "undecided slot and could be revealed into"
    )

    done = 0
    for batch in grid:
        t0 = time.perf_counter()
        prompt_ids, attn = be.prompt_array([chats[r["id"]] for r in batch], device, pad_id)
        assert attn is None, (
            f"batch {[r['id'] for r in batch]} was padded; every batch here holds one "
            "prompt length, and a sampler that cannot thread a padding mask is relying "
            "on that"
        )

        rows, canvas = record(be, mod, model, prompt_ids, meta, params,
                              end_ids=end_ids, attn=attn)
        # Wall clock per row, not per batch: `describe` prices a re-record as
        # `median(seconds) * len(stale)`, and the batch's own clock would inflate that by
        # the batch size. Amortised, it stays comparable to a batch-one run's throughput.
        elapsed = (time.perf_counter() - t0) / len(batch)

        for row, arrays, y in zip(batch, rows, canvas[-1]):
            done += 1
            chat = chats[row["id"]]
            dest = traj_dir / f"{slug(row['id'])}.npz"

            # Where the answer stops. A fixed-canvas sampler pads past this with its stop
            # token; a variable-length one simply never generates those slots, so they stay
            # masked. Either way the answer itself must be complete.
            content_len = arrays["content_len"]
            assert not (y[:content_len] == meta.mask_id).any(), (
                f"{row['id']}: mask token inside the answer. None of the stop tokens "
                f"{sorted(end_ids)} appear in the canvas, so content_len covers slots that "
                f"were never generated."
            )

            answer = tokenizer.decode(y[:content_len].tolist())

            tensor = posterior.PosteriorTensor(
                **arrays,
                prompt_ids=np.array(chat, dtype=np.int32),
                prompt_id=row["id"],
                prompt=row["prompt"],
                answer=answer,
                # No labels here. They are stage-2 state, they change under adjudication,
                # and a trajectory costs GPU-minutes: features.run joins them by id instead.
                extra="",
                model_id=meta.model_id,
                mask_id=int(meta.mask_id),
                vocab_size=int(meta.vocab_size),
                decoding_key=key,
                seconds=elapsed,
            )
            # The canvas is no longer stored, so this is the one place its derivation from
            # `held` and `argmax_id` is ever checked against the real thing. Silent if it
            # drifts.
            derived = posterior.replay(
                tensor, getattr(params, "editing_threshold", None)
            )[1][:content_len]
            if not np.array_equal(derived, y[:content_len]):
                raise Disagreement(row["id"], derived, y, content_len,
                                   arrays, out_dir, tensor)
            tensor.save(dest)   # checks its own invariants, then renames into place

            print(f"[{done}/{queued}] {row['id']}: {elapsed:.1f}s  "
                  f"{be.mem_gb():.2f} GB  {dest.stat().st_size / 1e6:.2f} MB  "
                  f"{int(tensor.scored().sum())} cells, {content_len}/{tensor.P} answer",
                  flush=True)

    print(f"done -> {out_dir}")
