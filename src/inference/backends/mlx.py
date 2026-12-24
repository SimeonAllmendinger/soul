"""MLX backend (Apple silicon only).

`import mlx.core` is absolute and resolves to the installed package, not to this module.
"""

import mlx.core as mx
import numpy as np


def prepare(model):
    mx.eval(model.parameters())


def mem_gb():
    """Peak allocation in GB."""
    get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return get() / 1e9


def prompt_array(chats, device=None, pad_id=0):
    """[B, L] left-padded token ids, and the attention mask, or None without padding.

    Same contract as the torch backend, which documents the padding side and the None mask.
    """
    width = max(len(c) for c in chats)
    ids = mx.array([[pad_id] * (width - len(c)) + list(c) for c in chats])
    if all(len(c) == width for c in chats):
        return ids, None
    return ids, mx.array([[0] * (width - len(c)) + [1] * len(c) for c in chats])


def reduce_step(logits, P):
    """Reduce one step's logits to the four stored planes, stacked as an mx.array.

    [4, B, G] float32, in `PosteriorTensor.PLANES` order. All four are full-vocabulary
    reductions and cannot be recomputed from the stored format. `argmax_id` is stored as
    float32, which is exact for ids below 2**24.
    """
    g = logits[:, P:]
    assert g.shape[-1] < 2 ** 24, (
        f"vocabulary of {g.shape[-1]} cannot carry argmax_id exactly in float32"
    )
    lp = g.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    prob = mx.exp(lp)
    return mx.stack([prob.max(-1),
                     mx.argmax(prob, axis=-1).astype(mx.float32),
                     -(prob * lp).sum(-1),
                     mx.exp(2 * lp).sum(-1)])


def to_host(steps):
    """Convert a trajectory's per-step arrays to one numpy array.

    MLX evaluates lazily, so a single `mx.eval` over the stack realises the whole trajectory.
    Narrow steps are padded on the right, as in the torch backend; the padded columns are
    never read.
    """
    w = max(s.shape[-1] for s in steps)
    if any(s.shape[-1] != w for s in steps):
        steps = [mx.pad(s, [(0, 0)] * (s.ndim - 1) + [(0, w - s.shape[-1])]) for s in steps]
    out = mx.stack(steps)
    mx.eval(out)
    return np.array(out)


def gen_state(x, P):
    """The canvas without the prompt, [B, G] int32.

    MLX arrays are immutable, so no copy is needed; the torch backend must clone.
    """
    return x[:, P:].astype(mx.int32)
