"""Convert one posterior tensor to a fixed-size `[C, GRID, POS]` array for the probe.

**Channels.** Five channels, read from the stored planes in physical units. Standardization
uses training-fold statistics at fit time and is not applied here, to avoid leakage:

    nll      -log max_prob     negative log-probability of the top token
    entropy  entropy_V         entropy over the full vocabulary
    renyi2   -log psq          collision entropy; its gap to `entropy` measures the tail
    held     the sampler's acceptance or the unmasked canvas, as a float
    flip     1 where the argmax differs from the previous step

`argmax_id` is not a channel: token ids are categorical, and a convolution over them has no
meaning. `flip` captures its changes over time and is 0 at step 0, which has no previous step.

No validity channel is needed, since each column is resampled within its own window and every
value in the array is defined.

**Time.** The time axis is that of the signals (`catalog.position_curves`): tau = 0 is the step
at which a column's block opened, tau = 1 the step at which it froze. For masked samplers the
block is derived from the run's manifest (`catalog.windows`). Columns whose window is a single
step are omitted. If no column remains, the result is None, and `data.arrays` counts the
trajectory as dropped.

**Position.** The remaining columns are resampled onto `POS` bins of normalized position, by
averaging within bins for longer answers and by linear interpolation for shorter ones. This
removes answer length from the array. `content_len` ranges from 15 to 512 in the recorded set
and is strongly associated with the source, so a classifier could otherwise use it as a proxy.
Length is evaluated separately in the `length only` baseline.
"""

from __future__ import annotations

import numpy as np

from src.inference.posterior import PosteriorTensor
from src.signals import catalog

#: Channel order of the array; see the module docstring.
CHANNELS = ("nll", "entropy", "renyi2", "held", "flip")

#: Number of bins on the normalized position axis. The median `content_len` of the
#: DiffusionGemma set is 83, so most answers are downsampled.
POS = 32

#: Lower bound for probabilities before the log, which keeps the result finite.
_FLOOR = 1e-12


def flips(tensor: PosteriorTensor, win=None) -> np.ndarray:
    """[T, P] float: 1 where a cell's argmax differs from the previous step.

    Only pairs in which both steps were scored are counted; otherwise every block boundary would
    produce flips. If `win` (`catalog.windows`) is given, the opening step of a window is also
    excluded. For samplers that score the whole canvas, the preceding step holds the model's
    prediction for a block it is not yet decoding.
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
    """Whether a sampler with a mask id decides every column in a single step.

    This holds for the autoregressive models, in which every column is its own block. They have
    no tau axis by construction, so the probe reads each column at the step that decided it and
    repeats the value over tau. For DiffusionGemma, a trajectory without a shape results from a
    very short run and is omitted.
    """
    cols, first, last = win
    return tensor.mask_id >= 0 and len(cols) > 0 and not ((last[cols] - first[cols]) >= 1).any()


def to_array(tensor: PosteriorTensor, pos: int = POS,
             run: dict | None = None) -> np.ndarray | None:
    """`[len(CHANNELS), catalog.GRID, pos]` float32, or None if the trajectory has no shape.

    None is returned if no column's window spans at least two steps. For samplers without a tau
    axis (`flat`), the array is the position profile repeated over tau. `run` is the run's
    manifest.json, which masked samplers require.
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
