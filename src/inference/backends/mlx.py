"""MLX backend. Apple silicon only, and the one LLaDA has always used.

The module name shadows nothing: Python 3 resolves `import mlx.core` absolutely, so it
reaches the real package rather than this file.
"""

import mlx.core as mx
import numpy as np


def prepare(model):
    mx.eval(model.parameters())


def mem_gb():
    """Peak allocation, which MLX does track."""
    get = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return get() / 1e9


def prompt_array(chats, device=None, pad_id=0):
    """[B, L] left-padded token ids, and the attention mask, or None when nothing padded.

    The torch backend documents why left and why the mask is None at batch one; this is the
    same contract. LLaDA's MLX model takes no mask at all, so in practice it only ever sees
    the unpadded case.
    """
    width = max(len(c) for c in chats)
    ids = mx.array([[pad_id] * (width - len(c)) + list(c) for c in chats])
    if all(len(c) == width for c in chats):
        return ids, None
    return ids, mx.array([[0] * (width - len(c)) + [1] * len(c) for c in chats])


def reduce_step(logits, P):
    """One step's logits -> the four planes posterior needs, stacked, as an mx.array.

    [4, B, G] float32, in `PosteriorTensor.PLANES` order. All four are full-vocabulary reductions and
    must happen here: none can be rebuilt afterwards from anything the format keeps.
    `argmax_id` rides in the float32 stack, exact for any id below 2**24.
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
    """A trajectory's worth of per-step arrays -> one numpy array, evaluated once.

    MLX is lazy, so the per-step arrays are unevaluated graphs until here; one `mx.eval`
    over the stack is what makes the whole trajectory a single realisation instead of one
    per step.

    Narrow steps are padded on the right, as in the torch backend and for the same reason:
    a growing canvas yields short logits early on and those columns are never read back.
    """
    w = max(s.shape[-1] for s in steps)
    if any(s.shape[-1] != w for s in steps):
        steps = [mx.pad(s, [(0, 0)] * (s.ndim - 1) + [(0, w - s.shape[-1])]) for s in steps]
    out = mx.stack(steps)
    mx.eval(out)
    return np.array(out)


def gen_state(x, P):
    """The canvas without the prompt, [B, G] int32.

    No copy needed on this side: MLX arrays are immutable, so the slice cannot alias a
    canvas the sampler later rewrites. The torch backend has to clone for exactly that
    reason -- see the note there.
    """
    return x[:, P:].astype(mx.int32)
