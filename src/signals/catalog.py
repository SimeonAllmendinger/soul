"""One posterior tensor in, every signal out -- the scalars and the normalized-time curves.

Five families, all model-free and all read off the stored planes (the paper, Section 4
§3.8 has the table):

    paper      the six scalars of `src.inference.features`, reused rather than re-derived
    level      how uncertain, on average: Rényi-2 entropy and the Shannon-Rényi gap
    final      the state each position ended in, read at `commit_step`
    shape      the *temporal* signature: each position's entropy trajectory on its own
               normalized time, averaged into one curve H(tau), then summarized
    dynamics   argmax churn and sampler acceptance over normalized time
    position   how the uncertainty is spread across the answer

**Normalized time.** A column's window is the run of steps its block was in flight. tau = 0
is the step the block opened, tau = 1 the step it froze. Each column is linearly resampled
onto `TAU` (21 points), so a prompt decided in 4 steps and one decided in 80 share an axis.
A column whose window is a single step has no shape and is left out of the shape family,
never padded.

Where the window comes from splits on `mask_id` (`windows`). DiffusionGemma computes only
the canvas in flight, so its scored set is the window: first to last scored step, one
canvas for most answers and two for the long ones. A masked sampler is read through its
block schedule instead (`block_schedule`), named by the run's `manifest.json`: since record
schema 11 most of them score far more than the block in flight on every step, so their
scored set says nothing about where the block was.

Only what is read on tau is windowed. `paper`, `level`, `position`, `flip_rate` and
`ent_rise_frac` average over `features.valid`, the scored cells: the window's own cells on
DiffusionGemma and Nemotron, everything the forward passes covered on the rest -- the whole
canvas, or every appended block for iLLaDA-var.

`final` reads `commit_step`, which splits on `mask_id` exactly as `PosteriorTensor` does: the first
held step for a masked model, the last scored step (the frozen canvas) for DiffusionGemma.
So `final_entropy` is CommitEntropy on LLaDA and FinalEntropy on DiffusionGemma -- the
same operator chain, a different event, documented rather than renamed per model.

Undefined is `None`, never NaN and never 0: a trajectory whose argmax never flipped has
no `late_flip_frac`, which is a different statement from all flips being early.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.inference import features
from src.inference.posterior import PosteriorTensor

#: Bump when a definition changes; the pipeline's cache is keyed on it.
#: 2: a masked sampler's window is its block schedule, not its scored set (record schema 11).
#: DiffusionGemma's values do not change.
CATALOG_VERSION = 2

#: Autoregressive baselines. Recorded through the masked-sampler interface, one column per
#: step, so each has the same schedule: every column a block of one.
AUTOREGRESSIVE = ("gemma4", "qwen25", "ministral3")

#: The normalized-time grid every position is resampled onto.
GRID = 21
TAU = np.linspace(0.0, 1.0, GRID)

#: Entropy has to rise by more than this (nats) between steps to count as a rise, so
#: bf16 jitter on a converged position does not read as reconsideration.
RISE_EPS = 1e-3

#: The curves stored per trajectory, each [GRID]: name -> the [T, P] plane it resamples.
CURVES = ("entropy", "nll", "held")


@dataclass(frozen=True)
class Signal:
    name: str
    family: str
    chain: str          # the operator chain, in the notation of the paper, Section 4
    reads: str          # which direction means more uncertain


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

#: Trajectory covariates written beside the signals. Not signals: `content_len` and `cut`
#: are what a length confound would be regressed out on.
COVARIATES = ("T", "P", "content_len", "cut", "n_canvases", "n_shape_positions")


# --- windows and resampling --------------------------------------------------


def block_schedule(tensor: PosteriorTensor, run: dict | None):
    """([P] the block each column belongs to, [T] the block each step was denoising).

    Decoding policy, so it comes from `run`, the run's manifest.json: LLaDA and iLLaDA split
    the answer into `gen_length // block_length` blocks of `steps / blocks` passes each,
    iLLaDA-var appends blocks of `steps_per_block` passes until the answer ends, and Dream
    has no blocks at all -- one window, the whole run.

    fast-dLLM differs on both axes. Its blocks are aligned to the whole sequence, so the
    first is whatever part of a block the prompt leaves over. And its sub-blocks spin until
    a confidence threshold clears, so the step a block closes on is data, not policy. That
    half is read off the commit record instead: every pass commits at least one blank of the
    block in flight, so a block closes on the step its last column committed -- except the
    block the answer ends in, whose columns past the EOS cut left no record, and which runs
    to the last step. Nemotron's blocks are the answer's, since its prompt sits in the
    cache, and its steps are read straight off the plane, which only ever holds the block
    in flight -- the commit record would misplace a pass that committed nothing.

    LLaDA2.1 needs neither piece of that arithmetic. Its blocks are the sequence's, like
    fast-dLLM's, and its close comes off coverage: it keeps scoring a block after that block
    closes, so coverage grows one block at a time and the distinct widths are the blocks in
    order. The commit record is the wrong instrument there twice over -- it closes a block at
    its last write, and this sampler spends refinement passes on a block that already holds
    no masks. `windows` checks the result against the trajectory either way, so both of those
    surface as a refusal rather than as a plausible number on the wrong axis.

    Dream has no blocks at all: every step is a forward pass over the whole canvas, so the
    answer is one block open for the whole trajectory. The autoregressive baselines (Gemma 4,
    Qwen2.5, Ministral 3) decide one column per step, so every column is a block of one and
    no column has a shape to resample.
    """
    if not run:
        raise ValueError(
            f"{tensor.prompt_id}: a masked sampler scores its whole canvas on every step, so "
            "its window is the block schedule, which lives in the run's manifest.json; "
            "pass that as `run`")
    name, s = run["sampler"], run["sampling"]
    col, step = np.arange(tensor.P), np.arange(tensor.T)
    if name in ("llada", "illada"):
        B = s["block_length"] or s["gen_length"]
        return col // B, step // (s["steps"] // (s["gen_length"] // B))
    if name == "illada-var":
        return col // s["block_length"], step // s["steps_per_block"]
    if name == "fastdllm":
        B, prompt_len = s["block_length"], len(tensor.prompt_ids)
        block = (prompt_len + col) // B - prompt_len // B
        return block, _closed_on_commit(block, tensor.commit_step, tensor.T)
    if name == "nemotron":
        # Blocks of the answer, not of the sequence: the prompt sits in the cache. Which
        # block a step denoised is read off the plane itself, because the plane is exactly
        # that block -- the cached prefix yields no logits and the tail is not in the forward.
        # The commit record cannot say it: a pass can clear no blank at all (0.9 threshold,
        # nothing that confident), and closing on the last commit hands that pass to the
        # next block, whose columns it never scored. results/nemotron-full-set, 16,224 rows
        # at --batch-size 8, refused on exactly that; the 50-prompt check had not met one.
        block = col // s["block_length"]
        scored = tensor.scored()
        live = scored.any(1)
        return block, np.where(live, block[scored.argmax(1)], -1)
    if name == "llada21":
        # Blocks of the sequence, like fast-dLLM's: this checkpoint reads
        # `prompt_length // block_length` off the absolute position, so the answer starts
        # wherever the prompt's tail leaves off inside its first block rather than on a
        # boundary. Answer-relative blocks fit only when the prompt happens to be a whole
        # number of them.
        B, prompt_len = s["block_length"], len(tensor.prompt_ids)
        block = (prompt_len + col) // B - prompt_len // B
        # And the close comes off coverage, not off the commit record. This sampler keeps
        # scoring a block after it closes, so coverage grows one block at a time and never
        # shrinks, and the distinct widths are the blocks in order. The commit record would
        # close a block at its last *write*, which is too early: up to `max_post_steps`
        # refinement passes follow a block that already holds no masks, and they would be
        # handed to the next block, whose columns are not scored yet.
        width = tensor.scored().sum(1)
        return block, np.searchsorted(np.unique(width), width)
    if name == "dream":
        # No blocks: every step is a forward pass over the whole canvas, so the answer is
        # one block open for the whole trajectory.
        return np.zeros(tensor.P, dtype=int), np.zeros(tensor.T, dtype=int)
    if name in AUTOREGRESSIVE:
        # Autoregressive: every column is a block of one, open for the single step that
        # decides it. Each window is that step, so no column has a shape to resample.
        return col, step
    raise ValueError(f"no block schedule is known for sampler {name!r}")


def _closed_on_commit(block, commit, T):
    """[T] the block each step was denoising, for a sampler whose per-block budget is data.

    A block closes on the step its last column settled: only the block in flight may write,
    so nothing after that step belongs to it. The block the answer ends in is the exception
    -- its columns past the EOS cut left no record -- and it runs to the last step.
    """
    decided = np.unique(block[commit >= 0])
    if not len(decided):
        return np.full(T, -1)
    close = np.array([commit[(block == b) & (commit >= 0)].max() for b in decided])
    close[-1] = T - 1
    return decided[np.searchsorted(close, np.arange(T))]


def windows(tensor: PosteriorTensor, run: dict | None = None):
    """(cols, first, last): the columns that have a window and, per column, the first and
    last step of it. `first`/`last` are [P]; read them only at `cols`.

    `run` is the run's manifest.json. DiffusionGemma needs none: it computes only the canvas
    in flight, so a column's first to last scored step *is* its window. A masked sampler is
    refused without one rather than guessed at -- its scored set would make every column's
    window the whole trajectory, and every shape signal would still come out a plausible
    number.

    The schedule is checked against the trajectory, not trusted. Every cell inside a window
    must be scored, and every column must have been decided inside its own window, since
    only the block in flight may commit; a manifest from another run fails one or the other.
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

    Returns (cols, curves) with curves [len(cols), GRID], or (empty, None) when no column
    has a shape. Columns sharing a window are interpolated together, and there are only
    ever a handful of distinct windows -- one per block. `win` is `windows(tensor, run)`;
    left out, it is computed here, which only a sampler without a mask token allows.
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
    # A curve that did not come down has no half-time, chord or steepest drop.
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
        # A flip at t compares t - 1 with t, so it is the window's only when both are in it.
        # Where the scored set is the window that is already so; on a whole-canvas plane the
        # step before a block opens holds the model's prior, and moving off it is not churn.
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

        # Acceptance given back: held at t, not at t+1, while the column is still in
        # flight. Zero under a ratchet; DiffusionGemma's real non-monotonicity otherwise.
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
    """Vazhentsev et al.'s trajectory dissimilarity, with a lexical `D`.

        u_AD      = (1/T) sum_t D(y~_t, y)
        u_AD^prog = (1/T) sum_t (t/T) D(y~_t, y)

    where `y~_t` is the argmax decoding at step `t` and `y` the final answer. Their `D` is a
    RoBERTa cross-encoder over the two decoded texts; ours is the share of scored positions whose
    argmax differs from the token the column ended on. That is a *lexical* stand-in, and it is
    the part a reader has to take on trust: on a fixed canvas the two agree on when a trajectory
    changed its mind, and disagree whenever a rewording keeps the meaning. Both are aligned by
    position, so no decoding and no second model is needed, and the signal costs one pass over a
    plane we already store.

    A step contributes only its scored cells -- for a blocked sampler that is the block in
    flight -- and a trajectory with no scored cell outside its final step has no trajectory to
    read, so both come back None (every autoregressive run, by construction).
    """
    cols, first, last = win
    if not len(cols) or not ((last[cols] - first[cols]) >= 1).any():
        return {"dissim_avg": None, "dissim_prog": None}   # no window spans two steps: no trajectory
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

    `signals` holds every name in `SIGNAL_NAMES` plus the `COVARIATES`, each a float or
    None. `curves` maps each of `CURVES` to a [GRID] array, or None where no column's
    window spans two steps. `run` is the run's manifest.json, which a masked sampler
    cannot do without (`windows`).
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
