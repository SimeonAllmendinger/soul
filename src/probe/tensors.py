"""One posterior tensor in, one fixed-shape `[C, GRID, POS]` array out.

The array is what a learned probe sees, and what it deliberately cannot see is as much of
the design as what it can.

**Channels.** Five, all read off the stored planes, all in physical units (standardization
happens at fit time on training-fold statistics, never here -- doing it in this module
would leak the test fold into every array):

    nll      -log max_prob     how sharp the top token was
    entropy  entropy_V         how uncertain over the whole vocabulary
    renyi2   -log psq          the collision entropy; with `entropy` it gives the tail gap
    held     the sampler's acceptance / the canvas ratchet, as a float
    flip     1 where the argmax differs from the previous step's

`argmax_id` itself is not a channel and cannot be: it is categorical over 126k tokens, and
a convolution over token ids is arithmetic on arbitrary integers. `flip` is the part of it
that is ordinal. Step 0 has no previous step, so its `flip` row is 0 by definition -- "no
flip observed", which is what a reduction over it should treat as absent.

There is no validity channel. After the time normalization below every point in the array
is a real interpolated value: a column is resampled *within its own window*, so there is
nothing outside the window left to mark.

**Time.** `catalog.position_curves` -- the signals' own convention, reused rather than re-derived,
so the probe and the scalars are reading the same axis. tau = 0 is the step a column's
block opened, tau = 1 the step it froze, and a masked sampler's block comes from the run's
manifest (`catalog.windows`). A column whose window is one step has no shape and is dropped,
exactly as for the signals; a trajectory where *no* column has one yields None and is counted out
by `data.build` rather than padded into the array as zeros.

**Position.** The surviving columns are resampled onto `POS` bins of normalized position.
Bin-mean going down (512 columns into 32: averaging keeps all of them, where sampling 32
would discard 94%), linear interpolation coming up (15 into 32). This is the normalization
that keeps answer length out of the array -- `content_len` spans 15..512 in the recorded
set and is a near-deterministic function of the source, so an array that preserved it would
hand a classifier provenance directly. Length stays available to the `shape` baseline,
where it is measured instead of smuggled.
"""

from __future__ import annotations

import numpy as np

from src.inference.posterior import PosteriorTensor
from src.signals import catalog

#: In array order. See the module docstring for what each one is and why `argmax_id` is not
#: among them.
CHANNELS = ("nll", "entropy", "renyi2", "held", "flip")

#: Bins on the normalized position axis. 32 against a median `content_len` of 83 in the
#: DiffusionGemma set: downsampling for most answers, upsampling for the short tail.
POS = 32

#: Probabilities are clipped before the log so a degenerate 0 becomes a large finite number
#: rather than an inf that poisons every reduction downstream.
_FLOOR = 1e-12


def flips(tensor: PosteriorTensor, win=None) -> np.ndarray:
    """[T, P] float: 1 where a cell's argmax differs from the step before.

    Only where *both* steps were scored -- an unscored neighbour is not a flip, it is the
    absence of an observation, and counting it would put a spike at every block boundary.
    Given `win` (`catalog.windows`), also never on the step a window opens: on a masked
    sampler's whole-canvas plane the step before holds the model's prior over the block,
    scored but not yet being decided, and moving off it is the same spike.
    """
    out = np.zeros((tensor.T, tensor.P))
    if tensor.T > 1:
        s = tensor.scored()
        both = s[1:] & s[:-1]
        out[1:] = np.where(both, tensor.argmax_id[1:] != tensor.argmax_id[:-1], 0.0)
    if win is not None:
        out[np.arange(tensor.T)[:, None] <= win[1][None, :]] = 0.0
    return out


def planes(tensor: PosteriorTensor, win=None) -> dict[str, np.ndarray]:
    """The [T, P] planes named by `CHANNELS`, in physical units."""
    with np.errstate(divide="ignore", invalid="ignore"):
        nll = -np.log(np.clip(tensor.max_prob.astype(np.float64), _FLOOR, 1.0))
        renyi2 = -np.log(np.clip(tensor.psq.astype(np.float64), _FLOOR, 1.0))
    return {
        "nll": nll,
        "entropy": tensor.entropy.astype(np.float64),
        "renyi2": renyi2,
        "held": tensor.held.astype(np.float64),
        "flip": flips(tensor, win),
    }


def _to_position_grid(curves: np.ndarray, pos: int) -> np.ndarray:
    """[n_cols, GRID] -> [pos, GRID] on normalized position."""
    n = len(curves)
    if n == 1:
        return np.repeat(curves, pos, axis=0)
    if n >= pos:
        edges = np.linspace(0, n, pos + 1).astype(int)
        return np.stack([curves[a:max(b, a + 1)].mean(0)
                         for a, b in zip(edges[:-1], edges[1:])])
    src, dst = np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, pos)
    return np.stack([np.interp(dst, src, curves[:, g])
                     for g in range(curves.shape[1])], axis=1)


def flat(tensor: PosteriorTensor, win) -> bool:
    """A masked sampler that decides every column in a single step: no tau axis by design.

    Gemma 4 is the case -- autoregressive, every column a block of one. Its trajectory is
    not too short to have a shape, it has none by construction, so the probe reads each
    column at the one step that decided it, constant over tau: the position axis alone.
    Without a mask token (DiffusionGemma) a shapeless trajectory is an accident of a very
    short run, and stays None.
    """
    cols, first, last = win
    return tensor.mask_id >= 0 and len(cols) > 0 and not ((last[cols] - first[cols]) >= 1).any()


def to_array(tensor: PosteriorTensor, pos: int = POS,
             run: dict | None = None) -> np.ndarray | None:
    """`[len(CHANNELS), catalog.GRID, pos]` float32, or None if the trajectory has no shape.

    None means no column's window spans two or more steps, so there is no trajectory to
    resample -- a real outcome for a very short run, and one the caller counts rather than
    fills in. The exception is a sampler with no tau axis at all (`flat`), whose array is
    its position profile repeated over tau. `run` is the run's manifest.json, which a
    masked sampler needs.
    """
    win = catalog.windows(tensor, run)
    cols, first, _ = win
    no_tau = flat(tensor, win)
    ps = planes(tensor, win)
    out = np.empty((len(CHANNELS), catalog.GRID, pos), dtype=np.float32)
    for i, name in enumerate(CHANNELS):
        if no_tau:
            curves = np.repeat(ps[name][first[cols], cols][:, None], catalog.GRID, axis=1)
        else:
            _, curves = catalog.position_curves(tensor, ps[name], win)
        if curves is None or not len(curves):
            return None
        out[i] = _to_position_grid(curves, pos).T        # [GRID, pos]
    if not np.isfinite(out).all():
        return None
    return out
