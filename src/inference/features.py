"""Compute uncertainty signals from recorded trajectories.

Requires neither a model nor a deep-learning framework: all signals are numpy reductions of
the stored posterior tensors. A signal added later does not require new generations.

Every signal is defined by three components:

    a [T, P] plane     one number per (step, position). The reduction over the vocabulary was
                       applied at record time and cannot be changed afterwards.
    a validity mask    the cells that hold a distribution inside the answer.
    a reduction        aggregation over t and p, each by mean or sum.

`reduce(..., level=...)` returns a scalar, a [P] vector or a [T] vector from the same plane
(see the paper, Section 4). `compute` uses the sequence level, since `signals.jsonl` contains
one row per prompt.

Not implemented: MCNLL, which requires additional forward passes of the generating model, and
AD / Progressive AD / D-CoCoA in their cross-encoder form.
"""

import json
from pathlib import Path

import numpy as np

from src.common.io import read_jsonl, write_jsonl
from src.inference.posterior import PosteriorTensor, replay, trajectory_paths
from src.inference.schema import SignalRow

# --- what counts ----------------------------------------------------------


def valid(tensor):
    """[T, P] cells holding a distribution inside the answer.

    Cells that were not computed are NaN in the stored planes. These are blocks the sampler
    had not opened yet and DiffusionGemma's frozen canvases, whose logits are not recomputed.

    Settled positions inside an open block are included; use `~tensor.held` to restrict a
    signal to undecided cells. `record` applies the EOS cut before saving, so no cell exists
    beyond `content_len`. The position of the stop token itself is included.
    """
    return tensor.scored()


def commits(tensor):
    """Whether the sampler commits tokens.

    False for multinomial diffusion: DiffusionGemma has no mask token (`mask_id` is -1) and
    resamples its canvas, so no step exists at which a position stops being masked. Signals
    based on this step are undefined for that model, not zero.
    """
    return tensor.mask_id >= 0


def commit_step(tensor):
    """The step at which each column settled, according to the tensor's sampler.

    For a sampler that rewrites slots, this is the last write, which `held` does not show; see
    `posterior.replay`. `run` attaches `editing_threshold` from the manifest to the tensor. The
    attribute is not a field and is therefore not written by `PosteriorTensor.save`.
    """
    return replay(tensor, getattr(tensor, "editing_threshold", None))[0]


# --- reduction ------------------------------------------------------------


def _collapse(plane, mask, op, axis):
    """Sum or mean over `axis`, counting only masked cells.

    An empty selection yields NaN. A sum of 0.0 would enter the next reduction as a real value.
    """
    n = mask.sum(axis)
    s = np.where(mask, plane, 0.0).sum(axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s if op == "sum" else s / n
    return np.where(n > 0, out, np.nan)


def reduce(tensor, plane, ops, level="sequence"):
    """Collapse a [T, P] signal plane.

        level="sequence"  -> scalar    reduce over t, then p
        level="position"  -> [P]       reduce over t only
        level="step"      -> [T]       reduce over p only

    `ops` is `(op_t, op_p)`, each "mean" or "sum". The choice matters: FlipCount sums over
    steps and averages over positions, whereas Remask does the opposite. Averaging over both
    axes would turn FlipCount into flips per step, which ranks prompts differently when T
    varies between them.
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

    Following the paper, Section 4, TrajNLL has no leading minus, unlike CommitNLL. It is thus
    a log-likelihood: values are negative, and higher values mean higher confidence.
    """
    with np.errstate(divide="ignore"):
        return np.log(tensor.max_prob.astype(np.float64))


def _traj_entropy(tensor):
    """Full-vocabulary entropy, computed exactly at record time."""
    return tensor.entropy.astype(np.float64)


def _commit_nll(tensor):
    """Surprise at the step at which each position settled, NaN elsewhere.

    Each column has one valid cell, so `op_t` has no effect and the reduction over p is the mean
    over answer positions. `held` is the state at the end of a step, so the distribution at
    `commit_step` is the one from which the token was chosen. For an editing sampler,
    `commit_step` is the last write.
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

    Row 0 is NaN because it has no previous step. Pairs in which either step is unscored are
    also NaN; the id -1 of an unscored cell would otherwise count as a flip.
    """
    ids = tensor.argmax_id
    plane = np.full((tensor.T, tensor.P), np.nan)
    if tensor.T > 1:
        known = ids >= 0
        both = known[1:] & known[:-1]
        plane[1:] = np.where(both, (ids[1:] != ids[:-1]).astype(np.float64), np.nan)
    return plane


def _remask(tensor):
    """1 where a settled position was masked again, i.e. a 1 followed by a 0 in `held`.

    Zero for all samplers in this repository, which never remask. None means that the signal is
    undefined for the model.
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
    """Every signal for one trajectory at the sequence level, None where undefined.

    Other aggregation levels are available through `reduce`.
    """
    out = {"nfe": float(tensor.T)}
    for name, (plane_of, ops) in SIGNALS.items():
        plane = plane_of(tensor)
        out[name] = None if plane is None else float(reduce(tensor, plane, ops))
    return out


# --- driver ---------------------------------------------------------------


def _row(tensor, labels):
    # The benchmark's label fields are joined here and not read from the trajectory, so that
    # changed labels do not require new generations.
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
    """id -> the label fields of the prompt file.

    A missing file is not an error; the rows then have no labels.
    """
    if prompts_path is None or not Path(prompts_path).exists():
        return {}
    return {
        row["id"]: {k: v for k, v in row.items() if k not in ("id", "prompt")}
        for _, row in read_jsonl(prompts_path)
    }


def run(run_dir, prompts_path=None):
    """Recompute every signal for a finished run.

    `PosteriorTensor.load` rejects trajectories written under a different record schema. Labels
    are joined from `prompts_path` by id. Older trajectories contain their labels in `extra`,
    which is used for ids that the prompt file does not cover.
    """
    run_dir = Path(run_dir)
    paths = trajectory_paths(run_dir)
    if not paths:
        # Without this check, a mistyped run id would produce an empty output file.
        raise FileNotFoundError(f"{run_dir / 'traj'} holds no trajectories")

    labels = labels_by_id(prompts_path)

    # Decoding policy is stored in the manifest. The value is None for samplers that do not
    # rewrite, and `commit_step` then uses the stored planes directly.
    manifest = run_dir / "manifest.json"
    editing_threshold = (
        json.loads(manifest.read_text()).get("sampling", {}).get("editing_threshold")
        if manifest.exists() else None
    )

    def rows():
        # Load one trajectory at a time: a P = 2048 tensor takes about 100 MB in memory.
        for path in paths:
            tensor = PosteriorTensor.load(path)
            if editing_threshold is not None:
                tensor.editing_threshold = editing_threshold
            yield _row(tensor, labels.get(tensor.prompt_id) or json.loads(tensor.extra or "{}"))

    out = run_dir / "signals.jsonl"
    n = write_jsonl(out, rows())
    print(f"{n} records -> {out}")
    return out
