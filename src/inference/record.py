"""Run a model once per prompt and record the denoising trajectory.

This module contains everything that needs the generating model's weights. It is written
against the adapter contract:

    load(model_id)                            -> (model, tokenizer, meta)
    diffusion_steps(model, prompt_ids, meta, params) -> yields (step, block, logits, x)
    SamplingParams                            -> the adapter's own dataclass

A new model requires a new adapter module and one entry in SAMPLERS.

An adapter that can process several prompts per forward pass declares `BATCHED = True` and may
accept a fifth argument, `attn`, the left-padding mask from `be.prompt_array`. For all other
adapters `run` rejects batch sizes above one before loading a model.

`batch_grid` forms batches of equal tokenised length, so `attn` is always `None` in practice.
Two samplers depend on this: `nemotron` would attend to padding without an error, and
`llada21` aligns its blocks to absolute positions. For the others it ensures that a batched
row uses the same attention kernel as a single one, since passing a mask selects a different
kernel.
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
    # The four diffusion LMs of the paper and their three matched causal LMs.
    "diffusiongemma": "src.inference.diffusiongemma",
    "dream": "src.inference.dream",
    "nemotron": "src.inference.nemotron",
    "llada21": "src.inference.llada21",
    "gemma4": "src.inference.gemma4",
    "qwen25": "src.inference.qwen25",
    "ministral3": "src.inference.ministral3",
}

# Defined in `posterior` together with the format; re-exported for callers of this module.
RECORD_SCHEMA = posterior.RECORD_SCHEMA


class StaleTrajectories(RuntimeError):
    """Recorded trajectories that no longer match the code or the decoding flags."""


class MissingPrompts(RuntimeError):
    """The labeled prompt set has not been built, or holds nothing yet."""


class Disagreement(AssertionError):
    """The derived final tokens differ from the canvas the sampler produced.

    Writes the evidence to `<out_dir>/failed/<id>.npz`: the derived ids, the sampler's final
    canvas, and the planes from which the ids were derived. The trajectory itself is not saved
    in this case, so a diagnosis would otherwise require another model run.

    Observed once in eleven prompts of a batched LLaDA2.1 run (one column of 128) and never at
    batch size one.
    """

    def __init__(self, prompt_id, derived, canvas, content_len, arrays, out_dir, tensor):
        wrong = np.flatnonzero(derived != canvas[:content_len])
        dest = Path(out_dir) / "failed" / f"{slug(prompt_id)}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dest,
            # the disagreement
            derived=derived, canvas=canvas[:content_len], wrong=wrong,
            # the planes from which `derived` was computed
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
    """Short digest of all parameters that determine a trajectory's contents."""
    payload = json.dumps(
        {"model_id": model_id, "sampling": vars(params)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _vintage(path):
    """(record_schema, decoding_key, seconds) of a recorded trajectory.

    np.load is lazy, so only these scalars are read and a whole run can be classified before
    the model is loaded.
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
    """Split prompts into (current, stale, missing, seconds). `stale` rows include a reason."""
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
    """The set of token ids that end an answer for this adapter.

    Three sources, in order of precedence:

      * `STOP_TOKEN` on the adapter, given as a token string such as `<|im_end|>`, for samplers
        whose own loop stops on it.
      * the model's `generation_config.eos_token_id`, which upstream `generate()` uses. It may
        contain several ids; DiffusionGemma defines three.
      * the tokenizer's eos token.

    With a wrong stop token, `content_len` extends beyond the answer and the "mask token inside
    the answer" assertion in `run` fails.
    """
    token = getattr(mod, "STOP_TOKEN", None)
    if token is not None:
        tid = tokenizer.convert_tokens_to_ids(token)
        # `convert_tokens_to_ids` returns the unknown-token id for an unknown string, not
        # None, so the result must be compared with that id.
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
    """The backend declared by an adapter; MLX by default."""
    return backends.load(getattr(mod, "BACKEND", "mlx"))


def load_prompts(path, take=None):
    """Read the benchmark (`data/soul.jsonl`), one row per prompt.

    Only `id` and `prompt` are used here. Labels are joined to the signals by id in
    `features.run` and are not stored in the trajectory.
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
    """Filename-safe form of a prompt id.

    Ids such as `ambigqa/train/-1234567890` contain slashes. The original id is stored inside
    the npz file.
    """
    return re.sub(r"[^A-Za-z0-9._-]", "_", prompt_id)


def _chat_ids(tokenizer, prompt):
    """Prompt token ids as a list, independent of the tokenizer's return type.

    mlx_lm returns a plain list, transformers a BatchEncoding.
    """
    out = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )
    ids = out["input_ids"] if not isinstance(out, (list, tuple)) else out
    if ids and isinstance(ids[0], (list, tuple)):     # some templates return a batch
        ids = ids[0]
    return list(ids)


def answer_end(canvas, end_ids, width):
    """Position of the first stop token in a canvas, or `width` if there is none.

    Applied to the final canvas to determine `content_len` and the EOS cut.
    """
    hit = np.flatnonzero(np.isin(canvas, list(end_ids))) if end_ids else np.empty(0, int)
    return int(hit[0]) if len(hit) else width


def held_plane(canvas, held, mask_id, G):
    """[T, G] bool: 1 where a cell keeps its token for the next step.

    With a mask token, a cell keeps its token as soon as its slot is no longer masked, so the
    plane follows from the canvas after each step. Without one (DiffusionGemma), every cell
    always holds a token, and the adapter supplies the sampler's acceptance mask per step.

    The plane is stored because the set of scored cells does not show when a column settled.
    """
    if mask_id >= 0:
        return np.stack([c != mask_id for c in canvas])
    return np.stack(held).astype(bool)


def _block_end_step(blocks, t):
    """One past the last step of the block to which step `t` belongs.

    A row is complete once its last blank inside the cut is filled, but its block is still
    denoised to the end, as it would be at batch size one. Only later blocks are due to other
    rows in the batch.
    """
    return len(blocks) - blocks[::-1].index(blocks[t])


def record(be, steps_module, model, prompt_ids, meta, params, end_ids=(), attn=None):
    """Run the sampler and reduce each step into the posterior tensor.

    Returns `(rows, canvas)`: one `arrays` dict per row of the batch, and the [T, B, G] canvas
    after each step. The canvas is not stored, since `PosteriorTensor.final_ids` derives the
    final tokens from the planes; `run` uses it to decode the answer and to verify this
    derivation.

    `attn` is the padding mask from `be.prompt_array`, or `None` if no row was padded.

    Every column for which a step produced logits is scored, including closed blocks and blocks
    not yet opened. NaN marks only what the model did not compute: blocks a variable-length
    sampler has not appended yet, and the prefix DiffusionGemma has frozen into its cache.

    The EOS cut then removes everything after the stop token (`p > content_len`); the stop token
    itself is kept. The cut is applied at the end, because `content_len` is known only once the
    trajectory is complete.

    The block schedule is decoding policy and is stored in `manifest.json`, not here.

    A sampler yields `(step, block, logits, x)` and optionally two further elements. The fifth
    lists the answer positions covered by its logits, in ascending order, for samplers that
    extend their canvas or cache decoded blocks; all other positions of that step are NaN. The
    sixth marks which of these columns the step accepted (DiffusionGemma) or wrote (LLaDA2.1),
    where the canvas does not show this.

    Framework-specific operations are provided by `be`, a module from src.inference.backends.
    """
    P = prompt_ids.shape[1]
    mask_id = int(meta.mask_id)

    G = None
    canvas, windows, held, blocks = [], [], [], []
    plane_steps = []

    # Only batched samplers accept the mask.
    kw = {"attn": attn} if attn is not None else {}

    for _t, item in enumerate(
            steps_module.diffusion_steps(model, prompt_ids, meta, params, **kw)):
        _step, block, logits, x = item[:4]
        supplied = item[4] if len(item) > 4 else None
        kept = item[5] if len(item) > 5 else None
        xg = be.gen_state(x, P)

        if G is None:
            # The canvas can be wider than gen_length if a sampler aligns its blocks. Reading
            # the shape requires no synchronisation.
            G = xg.shape[-1]
        cols = np.arange(G) if supplied is None else supplied

        # Logits yielded with explicit columns exclude the prompt; all others include it.
        plane_steps.append(be.reduce_step(logits, 0 if supplied is not None else P))
        # All columns with logits are kept, regardless of the block they belong to. Columns
        # outside `cols` had no forward pass and remain NaN.
        blocks.append(block)
        windows.append(cols)

        if kept is not None:
            # [B, G]. DiffusionGemma returns a single row, LLaDA2.1 the whole batch.
            k = np.atleast_2d(np.asarray(kept))
            full = np.zeros((k.shape[0], G), dtype=bool)
            full[:, cols] = k
            held.append(full)

        canvas.append(xg)

    # The only transfer to the host.
    planes_host = be.to_host(plane_steps)       # [T, 4, B, G]
    canvas = be.to_host(canvas)                 # [T, B, G]

    # One row per batch row, or a single row for DiffusionGemma, which runs at batch size one.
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

        # The cells accepted or written per step, where the sampler reports them. LLaDA2.1 must
        # report its writes: its rule uses a confidence in the logits' dtype, `max_prob` is
        # stored in float32, and the two can fall on opposite sides of the threshold
        # (results/llada21-repro3, column 39: 0.501 against 0.500). For the other samplers
        # `held` shows when a column was written.
        row = None if wrote is None else wrote[:, 0 if wrote.shape[1] == 1 else b]
        arrays["held"] = held_plane(canvas[:, b], list(row) if row is not None else [],
                                    mask_id, G)
        # Without a mask token (DiffusionGemma), the reported plane is acceptance and becomes
        # `held`. With one, `held` follows from the canvas and the reported plane contains the
        # writes.
        if row is not None and mask_id >= 0:
            arrays["wrote"] = row.copy()

        # EOS cut, applied to all planes so that they agree on which cells are scored.
        content_len = answer_end(canvas[-1, b], end_ids, G) if len(canvas) else 0
        for name in arrays:
            arrays[name][:, content_len + 1:] = -1 if name == "argmax_id" else (
                False if name in ("held", "wrote") else np.nan)

        # Trim T per row. A batch runs until its last row is finished, so rows that finish
        # earlier contain trailing steps that would not exist at batch size one. These steps
        # score settled columns against a longer context and must be removed.
        #
        # Masked samplers: a row is finished once no mask remains inside the cut, and it keeps
        # all steps up to the end of that block.
        #
        # Without a mask token (DiffusionGemma, batch size one): the last scored step.
        #
        # LLaDA2.1: a row can exhaust its refinement budget while the model still prefers a
        # different token. The sampler rejects that write, but the planes of later steps
        # recorded for other rows would show the preference (observed in results/llada21-repro:
        # one column of 128, confidence 0.501 against a threshold of 0.500). The row therefore
        # ends at the last step that changed its canvas.
        if getattr(params, "editing_threshold", None) is not None:
            changed = np.flatnonzero((canvas[1:, b] != canvas[:-1, b]).any(1))
            # Step 0 always writes, so a row without later changes keeps one step.
            T = int(changed[-1]) + 2 if len(changed) else 1
        elif mask_id >= 0:
            done = np.flatnonzero(arrays["held"][:, :content_len + 1].all(1))
            # A row without a stop token that still contains masks at the canvas limit used all
            # steps and keeps them.
            T = _block_end_step(blocks, int(done[0])) if len(done) else len(blocks)
        else:
            live = np.flatnonzero(np.isfinite(arrays["entropy"]).any(1))
            T = int(live[-1]) + 1 if len(live) else 0
        for name in arrays:
            arrays[name] = arrays[name][:T]

        arrays["content_len"] = content_len
        arrays["stop_ids"] = np.array(sorted(end_ids), dtype=np.int32)
        # Number of columns with logits per step. Recorded before the EOS cut, after which it
        # can no longer be derived.
        arrays["coverage"] = np.array([len(w) for w in windows[:T]], dtype=np.int32)
        out.append(arrays)

    return out, canvas


def _framework_versions():
    """Versions of the installed frameworks among mlx, mlx_lm and torch."""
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
    """Parse `I/N` into a 1-based (index, count). Raises ValueError on anything else."""
    try:
        i, n = (int(part) for part in str(text).split("/", 1))
    except ValueError:
        raise ValueError(f"shard {text!r} is not I/N, e.g. 3/8") from None
    if n < 1 or not 1 <= i <= n:
        raise ValueError(f"shard {text!r}: need 1 <= I <= N and N >= 1")
    return i, n


def batch_grid(lengths, batch_size, shard=None):
    """Group prompt ids into batches that need no padding. `shard` selects the Ith of N slices.

    `lengths` is `{prompt_id: prompt token length}`. Each batch contains a single length, so
    `be.prompt_array` never pads and returns no attention mask. Samplers that cannot use a
    padding mask can therefore be batched, and all others use the same attention kernel as at
    batch size one.

    A group of n prompts is split into `ceil(n / batch_size)` batches of nearly equal size: 17
    prompts at batch size 16 become 9+8, not 16+1. The number of forward passes is the same, but
    batches of size one occur only for lengths that a single prompt has.

    `shard` selects every Nth batch, not every Nth prompt. Striding over prompts would spread
    each length group across the jobs and reduce the batch sizes.

    The grid must be built from the whole prompt set. Jobs started at different times see
    different sets of missing prompts, and grids built from those would overlap or leave gaps.
    The caller removes recorded rows afterwards, which keeps the lengths within a batch equal.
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
    """Determine what a run would do, without loading a model. Used by `status` and `run`.

    `take` selects the first N prompts of the benchmark. The classification covers the whole
    prompt set and ignores shards: all shards share one directory and one manifest, and the
    batch grid they slice requires the tokenizer.
    """
    mod = adapter(sampler)
    params = mod.SamplingParams(**(sampling or {}))
    key = decoding_key(model_id, params)
    prompts = load_prompts(prompts_path, take)
    traj_dir = Path(out_dir) / "traj"
    return (params, key, prompts) + classify(prompts, traj_dir, key)


def describe(stale, seconds):
    """Summarise why trajectories are stale and estimate the time to re-record them."""
    reasons = Counter(reason for _, reason in stale)
    lines = [f"  {n:4d}  {reason}" for reason, n in reasons.most_common()]
    if seconds:
        est = median(seconds) * len(stale)
        lines.append(f"  ~{est / 60:.0f} min to re-record, from {len(seconds)} recorded timings")
    return "\n".join(lines)


def run(prompts_path, out_dir, *, model_id, sampler="diffusiongemma", sampling=None,
        take=None, redo=None, device=None, batch_size=1, shard=None):
    """Generate and record one trajectory per prompt.

    Runs are resumable: prompts already recorded under this schema and these decoding
    parameters are skipped. Trajectories recorded under different ones are stale, and the run
    stops unless redo="stale" (re-record these) or redo="all" (re-record everything) is given.

    `shard` is `(I, N)` and selects one of N disjoint slices of the batch grid, so that N jobs
    can fill one run directory in parallel (see `batch_grid`).
    """
    params, key, prompts, current, stale, missing, seconds = plan(
        prompts_path, out_dir, model_id=model_id, sampler=sampler, sampling=sampling,
        take=take,
    )
    mod = adapter(sampler)

    # Batching must be declared by the adapter. Checked here, before loading weights, so that
    # it also applies to library callers.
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

    # `take` is recorded because it determines which prompts the run covers. `batch_size` is an
    # execution parameter and not part of `decoding_key`; it is recorded because `seconds` is
    # averaged over the batch. `shards` is the number of shards only, so that all jobs of a run
    # write the same manifest.
    cfg = {
        "prompts": str(prompts_path), "take": take,
        "sampler": sampler, "sampling": vars(params), "batch_size": batch_size,
        "shards": shard[1] if shard else None,
    }
    # The check for stale trajectories above ensures that all files share this decoding key.
    (out_dir / "manifest.json").write_text(json.dumps(manifest(cfg, meta, params, key), indent=2))

    # Tokenise the whole prompt set, not only the missing prompts, so that every shard computes
    # the same batch grid (see `batch_grid`).
    chats = {row["id"]: _chat_ids(tokenizer, row["prompt"]) for row in prompts}
    by_id = {row["id"]: row for row in prompts}

    # Removing recorded rows keeps the lengths within a batch equal.
    grid = [[by_id[i] for i in b if i in todo_ids]
            for b in batch_grid({i: len(c) for i, c in chats.items()}, batch_size, shard)]
    grid = [b for b in grid if b]

    queued = sum(len(b) for b in grid)
    where = f"shard {shard[0]}/{shard[1]}: " if shard else ""
    print(f"{where}{queued} prompts in {len(grid)} batches", flush=True)

    # The pad token must differ from the mask token: `held_plane` interprets a mask as an
    # undecided slot, and a masked sampler could reveal a padded one. The grid avoids padding,
    # but `prompt_array` still receives the pad id.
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
        # Time per row, not per batch: `describe` multiplies the median by the number of rows.
        elapsed = (time.perf_counter() - t0) / len(batch)

        for row, arrays, y in zip(batch, rows, canvas[-1]):
            done += 1
            chat = chats[row["id"]]
            dest = traj_dir / f"{slug(row['id'])}.npz"

            # A fixed-canvas sampler fills the slots after the answer with its stop token; a
            # variable-length sampler leaves them masked. The answer itself must contain no
            # mask.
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
                # Labels are joined by id in `features.run`, so that label changes do not
                # require new generations.
                extra="",
                model_id=meta.model_id,
                mask_id=int(meta.mask_id),
                vocab_size=int(meta.vocab_size),
                decoding_key=key,
                seconds=elapsed,
            )
            # The canvas is not stored, so its derivation from the planes is verified here.
            derived = posterior.replay(
                tensor, getattr(params, "editing_threshold", None)
            )[1][:content_len]
            if not np.array_equal(derived, y[:content_len]):
                raise Disagreement(row["id"], derived, y, content_len,
                                   arrays, out_dir, tensor)
            tensor.save(dest)   # verifies the invariants and writes atomically

            print(f"[{done}/{queued}] {row['id']}: {elapsed:.1f}s  "
                  f"{be.mem_gb():.2f} GB  {dest.stat().st_size / 1e6:.2f} MB  "
                  f"{int(tensor.scored().sum())} cells, {content_len}/{tensor.P} answer",
                  flush=True)

    print(f"done -> {out_dir}")
