"""Stage B: turn recorded trajectories into uncertainty signals.

No model and no framework -- pure numpy over the posterior tensors stage A wrote, so this runs in
seconds and in any environment. Generation is never repeated: a signal added later re-runs
this stage alone.

Every signal is built the same way, and that is the whole design:

    a [T, P] plane     one number per (step, position). The v-collapse already happened,
                       at record time, and cannot be redone without regenerating.
    a validity mask    which cells hold a real distribution inside the real answer.
    a reduction        collapse t and p, each with its own choice of mean or sum.

`the paper, Section 4` calls those the two collapses. Keeping the second one separate is what
lets the aggregation level stay open: the same plane gives a scalar, a [P] vector or a [T]
vector depending on `reduce(..., level=...)`. `compute` writes the sequence level because
`signals.jsonl` is one row per prompt; nothing else in here assumes that.

What is deliberately absent: MCNLL, which needs fresh forward passes from the generating
model and so cannot live in a stage that never loads one, and AD / Progressive AD /
D-CoCoA, which are specified in the paper, Section 4 but not implemented because the choice of
cross-encoder is still open.
"""

import json
from pathlib import Path

import numpy as np

from src.common.io import read_jsonl, write_jsonl
from src.inference.posterior import PosteriorTensor, replay, trajectory_paths
from src.inference.schema import SignalRow

# --- what counts ----------------------------------------------------------


def valid(tensor):
    """[T, P] cells holding a real distribution inside the real answer.

    One reason a cell does not count, answerable from the file itself: nothing was
    computed there, so its stored planes are NaN. That covers blocks the sampler had not
    opened yet, and diffusiongemma's frozen canvases, whose logits are never recomputed.

    Settled positions inside an open block *do* count. They are scored now, which they
    were not under the head-and-tail format, and a signal that wants only the cells the
    model was still deciding filters them with `~tensor.held`.

    Past the end of the answer used to be a second reason. It is now a property of the
    file rather than of this function: `record` applies the EOS cut before saving, so no
    cell exists past `content_len` to exclude. The stop token's own position survives the
    cut and counts -- it is the one cell where the decision to stop is visible.
    """
    return tensor.scored()


def commits(tensor):
    """Whether the trajectory marks commitment at all.

    False for multinomial diffusion. DiffusionGemma has no mask token, sets `mask_id` to
    -1, and resamples its canvas rather than ratcheting it, so "the step at which this
    position stopped being masked" is not an event that occurs there. Signals resting on
    it are undefined for that model, which is a different statement from zero.
    """
    return tensor.mask_id >= 0


def commit_step(tensor):
    """`commit_step`, read the way this tensor's own sampler settles a column.

    A sampler that rewrites slots it has already written settles a column at its *last*
    write, which `held` cannot show -- the slot holds a token either way. `replay` walks
    the column applying that sampler's rule, and needs the threshold it ran with.

    `run` annotates a tensor with `editing_threshold` when the run's manifest names one.
    The annotation is read-time only: it is decoding policy, it lives in `manifest.json`
    beside the block schedule, and `PosteriorTensor.save` writes fields -- this is not one.
    """
    return replay(tensor, getattr(tensor, "editing_threshold", None))[0]


# --- reduction ------------------------------------------------------------


def _collapse(plane, mask, op, axis):
    """Sum or mean over `axis`, counting only masked cells. Empty gives NaN, not zero.

    The NaN matters: a position with nothing valid under it has no value, and letting a
    `sum` return 0.0 there would feed a real zero into the next collapse and dilute it.
    """
    n = mask.sum(axis)
    s = np.where(mask, plane, 0.0).sum(axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s if op == "sum" else s / n
    return np.where(n > 0, out, np.nan)


def reduce(tensor, plane, ops, level="sequence"):
    """Collapse a [T, P] signal plane.

        level="sequence"  -> scalar    collapse t, then p
        level="position"  -> [P]       collapse t only
        level="step"      -> [T]       collapse p only

    `ops` is `(op_t, op_p)`, each "mean" or "sum", and it is not decoration. FlipCount
    sums over steps and means over positions; Remask does the opposite. Collapsing both
    axes with one mean would quietly turn FlipCount into flips-*per step*, a different
    quantity that ranks differently as soon as T varies between prompts -- which it does,
    for fastdllm and diffusiongemma, where T comes out of the run rather than a flag.

    The level is not a decision this module makes. Sequence is what `compute` writes,
    because signals.jsonl is one row per prompt. The other two exist so that choosing
    differently later is a call-site change instead of a rewrite.
    """
    m = valid(tensor) & np.isfinite(plane)
    if level == "step":
        return _collapse(plane, m, ops[1], axis=1)
    if level not in ("sequence", "position"):
        raise ValueError(f"unknown level {level!r}")

    per_pos = _collapse(plane, m, ops[0], axis=0)
    if level == "position":
        return per_pos
    return _collapse(per_pos, np.isfinite(per_pos), ops[1], axis=None)


# --- the planes -----------------------------------------------------------
#
# Each returns [T, P] float64, or None where the signal is undefined for this model.


def _traj_nll(tensor):
    """Log-likelihood of the argmax token at every cell, `log max_V(𝒫)`.

    NOTE the sign. the paper, Section 4 writes TrajNLL without a leading minus, unlike
    CommitNLL, so despite the name this is a log-*likelihood*: negative, higher meaning
    more confident, and ranking opposite to the other surprise columns. Implemented as the
    paper writes it. If it was meant to carry the minus, negate here and nowhere else.
    """
    with np.errstate(divide="ignore"):
        return np.log(tensor.max_prob.astype(np.float64))


def _traj_entropy(tensor):
    """Full-vocabulary entropy, recorded exactly rather than reconstructed from the head."""
    return tensor.entropy.astype(np.float64)


def _commit_nll(tensor):
    """Surprise at the exact step each position locked in, NaN everywhere else.

    One live cell per column, so the t-collapse picks it out whatever `op_t` is and the
    p-collapse is the mean over answer positions.

    The step is `commit_step`, the one at which the position settled on the token it kept.
    That is the right row and not one late: `held` is the state at the *end* of a step, so
    the step a position is revealed is the step it was still being decided going in. For an
    editing sampler it is the last write rather than the first, which is the whole of what
    `commit_step` above resolves.
    """
    if not commits(tensor):
        return None
    last = commit_step(tensor)
    plane = np.full((tensor.T, tensor.P), np.nan)
    p = np.flatnonzero(last >= 0)
    with np.errstate(divide="ignore"):
        plane[last[p], p] = -np.log(tensor.max_prob[last[p], p].astype(np.float64))
    return plane


def _flip_count(tensor):
    """1 where the argmax changed from the previous step.

    Row 0 is NaN because there is no previous step, and so is any pair where either step
    computed nothing: an unscored cell reads back as id -1, which would otherwise register
    as a flip both on the way into the gap and on the way out of it.
    """
    ids = tensor.argmax_id
    plane = np.full((tensor.T, tensor.P), np.nan)
    if tensor.T > 1:
        known = ids >= 0
        both = known[1:] & known[:-1]
        plane[1:] = np.where(both, (ids[1:] != ids[:-1]).astype(np.float64), np.nan)
    return plane


def _remask(tensor):
    """1 where a settled position went back to being masked.

    Read straight off `held`, which is now stored: a 1 followed by a 0 in a column is
    a remask and nothing else can produce one. Zero under every sampler we run, all of
    which ratchet. Kept because a sampler that remasks is a real variant, and because
    "never happened" and "cannot be asked" need to stay distinguishable -- the second is
    what a None means here.
    """
    if not commits(tensor):
        return None
    plane = np.full((tensor.T, tensor.P), np.nan)
    if tensor.T > 1:
        u = tensor.held
        plane[1:] = (u[:-1] & ~u[1:]).astype(np.float64)
    return plane


SIGNALS = {
    "traj_nll": (_traj_nll, ("mean", "mean")),
    "traj_entropy": (_traj_entropy, ("mean", "mean")),
    "commit_nll": (_commit_nll, ("mean", "mean")),
    "flip_count": (_flip_count, ("sum", "mean")),
    "remask": (_remask, ("mean", "sum")),
}


def compute(tensor):
    """Every signal for one trajectory, at the sequence level.

    None where a signal is undefined for the model that produced this tensor. Anything
    wanting a different aggregation calls `reduce` directly with the plane it wants;
    building a second output format for arrays nothing reads yet would be guessing.
    """
    out = {"nfe": float(tensor.T)}
    for name, (plane_of, ops) in SIGNALS.items():
        plane = plane_of(tensor)
        out[name] = None if plane is None else float(reduce(tensor, plane, ops))
    return out


# --- driver ---------------------------------------------------------------


def _row(tensor, labels):
    # The stage-2 fields (source, gold_answers, flags, ...) ride along so the signals sit
    # next to the labels they will be scored against, without a second lookup. They are
    # joined here rather than read off the trajectory: a relabel or an adjudication has to
    # reach the signals file without re-running generation.
    return SignalRow(
        record_schema=tensor.record_schema,
        decoding_key=tensor.decoding_key,
        prompt_id=tensor.prompt_id,
        prompt=tensor.prompt,
        answer=tensor.answer,
        model_id=tensor.model_id,
        T=tensor.T,
        P=tensor.P,
        content_len=tensor.content_len,
        labels=labels,
        signals=compute(tensor),
    )


def labels_by_id(prompts_path):
    """id -> the stage-2 fields, from `data/processed/prompts.jsonl`.

    A prompt file that does not exist is not an error: trajectories can be recorded ahead
    of the labels, and those rows carry none until the benchmark covers them.
    """
    if prompts_path is None or not Path(prompts_path).exists():
        return {}
    return {
        row["id"]: {k: v for k, v in row.items() if k not in ("id", "prompt")}
        for _, row in read_jsonl(prompts_path)
    }


def run(run_dir, prompts_path=None):
    """Recompute every signal for a finished run.

    No model, so this is seconds -- which is the point: a signal added later re-runs this
    stage and never generation. `PosteriorTensor.load` refuses anything not written under the
    current record schema, so a directory holding two vintages cannot get this far.

    Labels are joined from `prompts_path` by id, so a change to the benchmark costs a
    re-run of this step and never of generation. Trajectories written before that split carry their labels in `extra`;
    those stand in for ids the prompt file does not cover.
    """
    run_dir = Path(run_dir)
    paths = trajectory_paths(run_dir)
    if not paths:
        # Otherwise a typo'd run id writes an empty file and looks like it worked.
        raise FileNotFoundError(f"{run_dir / 'traj'} holds no trajectories")

    labels = labels_by_id(prompts_path)

    # Decoding policy, so it comes from the manifest rather than the cubes -- the same
    # place `lengths.py` reads the sampler from. None for every sampler that ratchets,
    # which leaves `commit_step` on its stored reading.
    manifest = run_dir / "manifest.json"
    editing_threshold = (
        json.loads(manifest.read_text()).get("sampling", {}).get("editing_threshold")
        if manifest.exists() else None
    )

    def rows():
        # One trajectory resident at a time. `_row` never looks back, and a whole run held
        # at once is the wrong shape of cost: a P = 2048 tensor inflates to about 100 MB, so
        # 500 prompts at once would want ~50 GB -- on a laptop, since
        # this stage deliberately does not run on the cluster.
        for path in paths:
            tensor = PosteriorTensor.load(path)
            if editing_threshold is not None:
                tensor.editing_threshold = editing_threshold
            yield _row(tensor, labels.get(tensor.prompt_id) or json.loads(tensor.extra or "{}"))

    out = run_dir / "signals.jsonl"
    n = write_jsonl(out, rows())
    print(f"{n} records -> {out}")
    return out
