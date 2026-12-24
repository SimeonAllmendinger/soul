"""Compute all signals and normalized-time curves from one posterior tensor.

The signals are grouped into six families (see the paper, Section 4):

    paper      the signals of `src.inference.features` and the trajectory dissimilarity
    level      average uncertainty: Rényi-2 entropy and the Shannon-Rényi gap
    final      the state in which each position ended, read at `commit_step`
    shape      temporal profile: each position's entropy trajectory on its own normalized time,
               averaged into one curve H(tau) and then summarized
    dynamics   argmax changes and sampler acceptance over normalized time
    position   distribution of the uncertainty across the answer

**Normalized time.** The window of a column consists of the steps during which its block was
denoised. tau = 0 is the step at which the block opened, tau = 1 the step at which it froze.
Each column is linearly resampled onto `TAU` (21 points), so that prompts with different
numbers of steps are comparable. Columns whose window is a single step are excluded from the
shape family.

The window is determined in one of two ways, depending on `mask_id` (`windows`).
DiffusionGemma computes only the current canvas, so a column's window extends from its first to
its last scored step. Masked samplers mostly score more than the current block, so their window
is derived from the block schedule in the run's `manifest.json` (`block_schedule`).

Only signals defined on tau use windows. `paper`, `level`, `position`, `flip_rate` and
`ent_rise_frac` average over all scored cells (`features.valid`): the window for DiffusionGemma
and Nemotron, the whole canvas for Dream, and all blocks opened so far for LLaDA2.1.

`final` reads `commit_step`, whose definition follows `PosteriorTensor`: the step at which a
masked model settled a token, and the last scored step for DiffusionGemma. `final_entropy` thus
corresponds to CommitEntropy for LLaDA2.1 and to FinalEntropy for DiffusionGemma.

Undefined signals are `None`, never NaN or 0. For example, `late_flip_frac` is undefined for a
trajectory without flips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.inference import features
from src.inference.posterior import PosteriorTensor

#: Increment when a definition changes; the cache of `pipeline` depends on it.
#: 2: the window of a masked sampler is its block schedule, not its scored set (record schema
#: 11). DiffusionGemma's values are unchanged.
CATALOG_VERSION = 2

#: Autoregressive baselines, recorded through the masked-sampler interface with one column per
#: step.
AUTOREGRESSIVE = ("gemma4", "qwen25", "ministral3")

#: The normalized-time grid every position is resampled onto.
GRID = 21
TAU = np.linspace(0.0, 1.0, GRID)

#: Minimum increase in entropy (nats) between steps that counts as a rise. Excludes bf16
#: rounding noise on converged positions.
RISE_EPS = 1e-3

#: The curves stored per trajectory, each [GRID]: name -> the [T, P] plane it resamples.
CURVES = ("entropy", "nll", "held")


@dataclass(frozen=True)
class Signal:
    name: str
    family: str
    chain: str          # the operator chain, in the notation of the paper, Section 4
    reads: str          # direction of higher uncertainty


CATALOG: tuple[Signal, ...] = (
    # --- paper (src.inference.features) ---
    Signal("nfe", "paper", "|T|", "higher = more steps"),
    Signal("traj_nll", "paper", "mean_P mean_T log max_V", "LOWER = more uncertain"),
    Signal("traj_entropy", "paper", "mean_P mean_T entropy_V", "higher = more uncertain"),
    Signal("commit_nll", "paper", "-mean_P log commit_T max_V", "higher; None w/o mask"),
    Signal("flip_count", "paper", "mean_P sum_T diff_T argmax_V", "higher = more churn"),
    Signal("remask", "paper", "sum_P mean_T remask", "None w/o mask"),
    Signal("dissim_avg", "paper", "mean_T d(argmax_V[t], final)",
           "higher = the answer kept changing; None w/o a tau axis"),
    Signal("dissim_prog", "paper", "mean_T (t/T) d(argmax_V[t], final)",
           "the same, weighting late disagreement more"),
    # --- level ---
    Signal("traj_renyi2", "level", "mean_P mean_T -log psq_V", "higher = more uncertain"),
    Signal("traj_tail_gap", "level", "mean_P mean_T (entropy_V + log psq_V)",
           "higher = heavier tail"),
    # --- final state ---
    Signal("final_entropy", "final", "mean_P commit_T entropy_V", "higher = more uncertain"),
    Signal("final_entropy_q90", "final", "q90_P commit_T entropy_V",
           "higher = worst positions less settled"),
    Signal("final_nll_max", "final", "max_P -log commit_T max_V",
           "higher = weakest token weaker (length-coupled)"),
    # --- temporal shape of H(tau) = mean_P resample_tau entropy_V ---
    Signal("ent_start", "shape", "H(0)", "entropy when the block opens"),
    Signal("ent_end", "shape", "H(1)", "entropy when the block freezes"),
    Signal("ent_drop_frac", "shape", "(H(0) - H(1)) / H(0)", "lower = resolves less"),
    Signal("ent_auc_norm", "shape", "integral H(tau)/H(0) dtau",
           "higher = uncertainty persists longer"),
    Signal("ent_half_time", "shape", "tau where H crosses H(1) + (H(0)-H(1))/2",
           "higher = resolves later"),
    Signal("ent_convexity", "shape", "mean_tau (chord - H) / (H(0)-H(1))",
           ">0 early collapse, <0 late collapse"),
    Signal("ent_steepest_time", "shape", "tau of max -dH/dtau", "higher = collapse later"),
    Signal("ent_rise_frac", "shape", "mean_P mean_T 1[entropy_{t+1} > entropy_t]",
           "higher = more reconsideration"),
    # --- dynamics ---
    Signal("flip_rate", "dynamics", "mean_P mean_T diff_T argmax_V",
           "flip_count per step, not per position"),
    Signal("settle_time", "dynamics", "mean_P tau(last flip)", "higher = argmax settles later"),
    Signal("settle_time_q90", "dynamics", "q90_P tau(last flip)",
           "higher = slowest positions settle later"),
    Signal("late_flip_frac", "dynamics", "flips at tau > 0.5 / all flips",
           "higher = churn concentrated late; None if no flips"),
    Signal("accept_half_time", "dynamics", "tau where mean_P resample held crosses 0.5",
           "higher = sampler keeps tokens later; None if never"),
    Signal("unaccept_rate", "dynamics", "mean_P mean_T 1[held_t & ~held_{t+1}]",
           "higher = more tokens given back"),
    # --- position ---
    Signal("pos_entropy_std", "position", "std_P mean_T entropy_V",
           "higher = uncertainty uneven across the answer"),
    Signal("pos_entropy_top10", "position", "share of sum_P mean_T entropy_V in top 10% of P",
           "higher = uncertainty concentrated in a few tokens"),
)

SIGNAL_NAMES = tuple(s.name for s in CATALOG)
FAMILIES = tuple(dict.fromkeys(s.family for s in CATALOG))

#: Trajectory covariates stored with the signals. `content_len` and `cut` are used to control
#: for answer length.
COVARIATES = ("T", "P", "content_len", "cut", "n_canvases", "n_shape_positions")


# --- windows and resampling --------------------------------------------------


def block_schedule(tensor: PosteriorTensor, run: dict | None):
    """([P] the block of each column, [T] the block denoised at each step).

    The schedule is decoding policy and is derived from `run`, the run's manifest.json, in a
    way specific to each sampler (see the comments below). `windows` verifies the result
    against the trajectory.
    """
    if not run:
        raise ValueError(
            f"{tensor.prompt_id}: a masked sampler scores its whole canvas on every step, so "
            "its window is the block schedule, which lives in the run's manifest.json; "
            "pass that as `run`")
    name, s = run["sampler"], run["sampling"]
    col, step = np.arange(tensor.P), np.arange(tensor.T)
    if name == "nemotron":
        # Blocks are relative to the answer, since the prompt is in the cache. A step scores
        # exactly the current block, so the block is read from the plane. The commit record is
        # not reliable here: a pass can commit nothing (threshold 0.9) and would then be
        # assigned to the next block, whose columns it did not score.
        block = col // s["block_length"]
        scored = tensor.scored()
        live = scored.any(1)
        return block, np.where(live, block[scored.argmax(1)], -1)
    if name == "llada21":
        # Blocks are relative to the sequence: the checkpoint computes
        # `prompt_length // block_length` from absolute positions, so the answer can start
        # inside a block.
        B, prompt_len = s["block_length"], len(tensor.prompt_ids)
        block = (prompt_len + col) // B - prompt_len // B
        # The current block is derived from coverage. The sampler continues to score closed
        # blocks, so coverage grows by one block at a time and its distinct widths correspond
        # to the blocks in order. The commit record would close a block at its last write and
        # assign up to `max_post_steps` refinement passes to the next block.
        width = tensor.scored().sum(1)
        return block, np.searchsorted(np.unique(width), width)
    if name == "dream":
        # No blocks: every step is a forward pass over the whole canvas, so the answer is a
        # single block.
        return np.zeros(tensor.P, dtype=int), np.zeros(tensor.T, dtype=int)
    if name in AUTOREGRESSIVE:
        # Every column is its own block, open for the single step that decides it. No column
        # has a temporal shape.
        return col, step
    raise ValueError(f"no block schedule is known for sampler {name!r}")


def windows(tensor: PosteriorTensor, run: dict | None = None):
    """(cols, first, last): the columns that have a window, and the first and last step of
    each window. `first` and `last` are [P] and valid only at `cols`.

    `run` is the run's manifest.json. DiffusionGemma does not need it, because it computes only
    the current canvas and the scored steps of a column form its window. For masked samplers it
    is required: their scored set would yield the whole trajectory as window, and the resulting
    shape signals would be wrong without an error.

    The schedule is verified against the trajectory: every cell inside a window must be scored,
    and every column must have been decided inside its own window. A manifest from a different
    run violates at least one of these conditions.
    """
    s = tensor.scored()
    if tensor.mask_id < 0:
        return np.flatnonzero(s.any(0)), s.argmax(0), tensor.T - 1 - s[::-1].argmax(0)

    block, step_block = block_schedule(tensor, run)
    first = np.full(tensor.P, -1)
    last = np.full(tensor.P, -1)
    for b in np.unique(step_block[step_block >= 0]):
        steps = np.flatnonzero(step_block == b)
        first[block == b], last[block == b] = steps[0], steps[-1]

    cols = np.flatnonzero(s.any(0))
    a, z = first[cols], last[cols]
    t = np.arange(tensor.T)[:, None]
    commit = tensor.commit_step[cols]
    misfits = {
        "a scored column in no block": (a < 0).any(),
        "an unscored cell inside a window": (((t >= a) & (t <= z)) & ~s[:, cols]).any(),
        "a column decided outside its own window":
            ((commit >= 0) & ((commit < a) | (commit > z))).any(),
    }
    if any(misfits.values()):
        raise ValueError(
            f"{tensor.prompt_id}: the {run['sampler']} schedule in this manifest does not fit "
            f"the trajectory -- {'; '.join(k for k, v in misfits.items() if v)}")
    return cols, first, last


def position_curves(tensor: PosteriorTensor, plane: np.ndarray, win=None):
    """Resample every column whose window spans at least two steps onto `TAU`.

    Returns (cols, curves) with curves [len(cols), GRID], or (empty, None) if there is no such
    column. Columns with the same window are interpolated together. `win` is
    `windows(tensor, run)`; it can be omitted only for samplers without a mask token.
    """
    cols, first, last = windows(tensor) if win is None else win
    cols = cols[(last[cols] - first[cols]) >= 1]
    if not len(cols):
        return cols, None
    plane = np.asarray(plane, dtype=np.float64)
    out = np.empty((len(cols), GRID))
    for a, b in {(int(first[p]), int(last[p])) for p in cols}:
        idx = np.flatnonzero((first[cols] == a) & (last[cols] == b))
        m = b - a + 1
        pos = TAU * (m - 1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, m - 1)
        w = pos - lo
        seg = plane[a:b + 1][:, cols[idx]]                    # [m, k]
        out[idx] = (seg[lo] * (1 - w)[:, None] + seg[hi] * w[:, None]).T
    return cols, out


def curve(tensor: PosteriorTensor, plane: np.ndarray, win=None):
    """The sequence-level curve: `position_curves` averaged over positions. [GRID] or None."""
    _, per = position_curves(tensor, plane, win)
    if per is None:
        return None
    with np.errstate(invalid="ignore"):
        c = np.nanmean(per, axis=0)
    return c if np.isfinite(c).all() else None


def crossing(y: np.ndarray, level: float, falling: bool) -> float | None:
    """First tau at which `y` reaches `level`, linearly interpolated. None if never."""
    hit = y <= level if falling else y >= level
    if not hit.any():
        return None
    i = int(hit.argmax())
    if i == 0:
        return 0.0
    y0, y1 = y[i - 1], y[i]
    frac = 0.0 if y1 == y0 else (y0 - level) / (y0 - y1)
    return float(TAU[i - 1] + frac * (TAU[i] - TAU[i - 1]))


# --- the families ------------------------------------------------------------


def _level(tensor: PosteriorTensor) -> dict:
    with np.errstate(divide="ignore"):
        renyi2 = -np.log(tensor.psq.astype(np.float64))
    gap = tensor.entropy.astype(np.float64) - renyi2
    return {
        "traj_renyi2": features.reduce(tensor, renyi2, ("mean", "mean")),
        "traj_tail_gap": features.reduce(tensor, gap, ("mean", "mean")),
    }


def _final(tensor: PosteriorTensor) -> dict:
    cs = tensor.commit_step
    p = np.flatnonzero(cs >= 0)
    if not len(p):
        return dict.fromkeys(("final_entropy", "final_entropy_q90", "final_nll_max"))
    ent = tensor.entropy[cs[p], p].astype(np.float64)
    with np.errstate(divide="ignore"):
        nll = -np.log(tensor.max_prob[cs[p], p].astype(np.float64))
    return {
        "final_entropy": ent.mean(),
        "final_entropy_q90": np.quantile(ent, 0.9),
        "final_nll_max": nll.max(),
    }


def _shape(tensor: PosteriorTensor, h: np.ndarray | None) -> dict:
    out = dict.fromkeys(("ent_start", "ent_end", "ent_drop_frac", "ent_auc_norm",
                         "ent_half_time", "ent_convexity", "ent_steepest_time"))

    e = tensor.entropy.astype(np.float64)
    both = np.isfinite(e[1:]) & np.isfinite(e[:-1])
    if both.any():
        out["ent_rise_frac"] = float((e[1:] > e[:-1] + RISE_EPS)[both].mean())
    else:
        out["ent_rise_frac"] = None

    if h is None:
        return out
    h0, h1 = float(h[0]), float(h[-1])
    span = h0 - h1
    out["ent_start"], out["ent_end"] = h0, h1
    if h0 > 0:
        out["ent_drop_frac"] = span / h0
        out["ent_auc_norm"] = float(np.trapezoid(h / h0, TAU))
    # Half-time, convexity and steepest drop are undefined if the entropy did not decrease.
    if span > 1e-6:
        out["ent_half_time"] = crossing(h, h1 + 0.5 * span, falling=True)
        chord = h0 - span * TAU
        out["ent_convexity"] = float(np.trapezoid((chord - h) / span, TAU))
        j = int(np.argmax(h[:-1] - h[1:]))
        out["ent_steepest_time"] = float((TAU[j] + TAU[j + 1]) / 2)
    return out


def _dynamics(tensor: PosteriorTensor, held_curve: np.ndarray | None, win) -> dict:
    out = dict.fromkeys(("flip_rate", "settle_time", "settle_time_q90", "late_flip_frac",
                         "accept_half_time", "unaccept_rate"))
    flips = features._flip_count(tensor)                    # [T, P], NaN row 0 and gaps
    if np.isfinite(flips).any():
        out["flip_rate"] = float(np.nanmean(flips))

    cols, first, last = win
    cols = cols[(last[cols] - first[cols]) >= 1]
    if len(cols):
        a, n = first[cols], last[cols] - first[cols]      # n = steps spanned, >= 1
        t = np.arange(tensor.T)[:, None]
        # A flip at t compares t - 1 with t, so both steps must lie inside the window. For
        # samplers that score the whole canvas, the step before a block opens holds a
        # prediction for a block not yet being decoded, and a change from it is not counted.
        inside = (t > a[None, :]) & (t <= last[cols][None, :])
        f = (np.nan_to_num(flips[:, cols]) > 0) & inside  # [T, k]
        tau = (t - a[None, :]) / n[None, :]               # [T, k], valid inside windows
        any_flip = f.any(0)
        last_flip = np.where(any_flip, tensor.T - 1 - f[::-1].argmax(0), a)
        settle = (last_flip - a) / n
        out["settle_time"] = float(settle.mean())
        out["settle_time_q90"] = float(np.quantile(settle, 0.9))
        total = f.sum()
        if total:
            out["late_flip_frac"] = float((f & (tau > 0.5)).sum() / total)

        # Withdrawn acceptance: held at t but not at t+1 while the column is in its window.
        # Zero for samplers that never remask; can be positive for DiffusionGemma.
        hd = tensor.held[:, cols]
        out["unaccept_rate"] = float((hd[:-1] & ~hd[1:])[inside[1:]].mean())

    if held_curve is not None:
        out["accept_half_time"] = crossing(held_curve, 0.5, falling=False)
    return out


def _position(tensor: PosteriorTensor) -> dict:
    v = features.reduce(tensor, tensor.entropy.astype(np.float64), ("mean", "mean"),
                        level="position")
    v = v[np.isfinite(v)]
    out = {"pos_entropy_std": None, "pos_entropy_top10": None}
    if len(v):
        out["pos_entropy_std"] = float(v.std())
        total = v.sum()
        if total > 0:
            k = max(1, math.ceil(0.1 * len(v)))
            out["pos_entropy_top10"] = float(np.sort(v)[-k:].sum() / total)
    return out


def _dissimilarity(tensor: PosteriorTensor, win) -> dict:
    """Trajectory dissimilarity of Vazhentsev et al. with a lexical distance `D`.

        u_AD      = (1/T) sum_t D(y~_t, y)
        u_AD^prog = (1/T) sum_t (t/T) D(y~_t, y)

    `y~_t` is the argmax decoding at step `t` and `y` the final answer. Vazhentsev et al. use a
    RoBERTa cross-encoder over the decoded texts as `D`. Here `D` is the share of scored
    positions whose argmax differs from the final token, which requires neither decoding nor a
    second model. Unlike the original, it also counts changes in wording that preserve the
    meaning.

    Each step contributes only its scored cells. If no window spans two steps, as for all
    autoregressive models, both values are None.
    """
    cols, first, last = win
    if not len(cols) or not ((last[cols] - first[cols]) >= 1).any():
        return {"dissim_avg": None, "dissim_prog": None}   # no window spans two steps
    scored = tensor.scored()
    final = tensor.final_ids
    steps, weights = [], []
    for t in range(tensor.T):
        live = scored[t] & np.isin(np.arange(tensor.P), cols)
        if not live.any():
            continue
        steps.append(float(np.mean(tensor.argmax_id[t, live] != final[live])))
        weights.append((t + 1) / tensor.T)
    if len(steps) < 2:
        return {"dissim_avg": None, "dissim_prog": None}
    d = np.asarray(steps)
    w = np.asarray(weights)
    return {"dissim_avg": float(d.mean()), "dissim_prog": float((w * d).sum() / len(d))}


# --- entry point -------------------------------------------------------------


def _clean(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def compute(tensor: PosteriorTensor, run: dict | None = None) -> tuple[dict, dict]:
    """(signals, curves) for one trajectory.

    `signals` contains every name in `SIGNAL_NAMES` and `COVARIATES`; signals are floats or
    None. `curves` maps each of `CURVES` to a [GRID] array, or None if no column's window spans
    two steps. `run` is the run's manifest.json, which masked samplers require (`windows`).
    """
    win = windows(tensor, run)
    with np.errstate(divide="ignore"):
        nll_plane = -np.log(tensor.max_prob.astype(np.float64))
    curves = {
        "entropy": curve(tensor, tensor.entropy, win),
        "nll": curve(tensor, nll_plane, win),
        "held": curve(tensor, tensor.held.astype(np.float64), win),
    }

    cols, first, last = win
    sig = {
        **features.compute(tensor),
        **_level(tensor),
        **_final(tensor),
        **_shape(tensor, curves["entropy"]),
        **_dynamics(tensor, curves["held"], win),
        **_position(tensor),
        **_dissimilarity(tensor, win),
    }
    sig = {name: _clean(sig[name]) for name in SIGNAL_NAMES}
    cov = {
        "T": tensor.T,
        "P": tensor.P,
        "content_len": tensor.content_len,
        "cut": bool(tensor.content_len >= tensor.P),
        "n_canvases": int(len(np.unique(first[cols]))) if len(cols) else 0,
        "n_shape_positions": int(((last[cols] - first[cols]) >= 1).sum()),
    }
    return {**sig, **cov}, curves
