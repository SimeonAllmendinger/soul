"""Torch backend for CUDA, MPS and CPU.

`import torch` is absolute and resolves to the installed package, not to this module.
"""

import torch


def resolve_device(name=None):
    """The named device if given; otherwise the first available of cuda, mps and cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare(model):
    model.eval()


def mem_gb():
    """Peak allocation on CUDA. MPS exposes no peak counter, so the current allocation is
    returned there."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e9
    return 0.0


def prompt_array(chats, device=None, pad_id=0):
    """[B, L] left-padded token ids and the matching attention mask, or None.

    With left padding the generated region starts at the same column in every row, so one `P`
    and the slice `[:, P:]` apply to the whole batch.

    The mask is `None` if no row was padded. Passing an all-ones mask instead would select a
    different SDPA kernel and change the last bits of the logits.
    """
    dev = resolve_device(device)
    width = max(len(c) for c in chats)
    ids = torch.tensor([[pad_id] * (width - len(c)) + list(c) for c in chats],
                       dtype=torch.long, device=dev)
    if all(len(c) == width for c in chats):
        return ids, None
    attn = torch.tensor([[0] * (width - len(c)) + [1] * len(c) for c in chats],
                        dtype=torch.long, device=dev)
    return ids, attn


# Maximum number of positions per full-vocabulary reduction. At a 126k vocabulary a float64
# row takes about 1 MB, so one temporary stays near 0.5 GB for any batch size. A 256-slot
# canvas at batch 16 (~4600 rows) needs nine passes per step.
# The value is fixed and does not adapt to free VRAM; lower it if a wider canvas runs out of
# memory.
CHUNK = 512


def _rows(logits):
    """Yield `logits` flattened to [N, V], at most CHUNK rows at a time.

    Chunks run along positions, never along the vocabulary. Each row therefore undergoes the
    same arithmetic as in the unchunked case and the results are bit-identical. Chunking the
    vocabulary would change the summation order, which can alter near-ties that decide which
    position is revealed.
    """
    flat = logits.reshape(-1, logits.shape[-1])
    for i in range(0, flat.shape[0], CHUNK):
        yield flat[i : i + CHUNK]


@torch.no_grad()
def reduce_step(logits, P):
    """Reduce one step's logits to the four stored planes, stacked on the device.

    [4, B, G] float32, in `PosteriorTensor.PLANES` order. All four are full-vocabulary
    reductions and cannot be recomputed from the stored format. A bf16 log-softmax would
    change the entropy in the third decimal, hence float32.

    The result stays on the device; `to_host` transfers it once per trajectory. `argmax_id`
    is stored as float32, which is exact for ids below 2**24 (asserted).
    """
    g = logits[:, P:]
    B, G = g.shape[:2]
    assert g.shape[-1] < 2 ** 24, (
        f"vocabulary of {g.shape[-1]} cannot carry argmax_id exactly in float32"
    )
    parts = ([], [], [], [])
    for chunk in _rows(g):
        lp = torch.log_softmax(chunk.float(), dim=-1)
        prob = lp.exp()
        max_prob, argmax_id = prob.max(dim=-1)
        parts[0].append(max_prob)
        parts[1].append(argmax_id.float())
        parts[2].append(-(prob * lp).sum(-1))
        parts[3].append((2 * lp).exp().sum(-1))
    return torch.stack([torch.cat(v).view(B, G) for v in parts])


def to_host(steps):
    """Convert a trajectory's per-step device tensors to one numpy array in one transfer.

    [T, 4, B, G] float32 for the planes and [T, B, G] int32 for the canvas amount to about
    one megabyte for 256 steps. Deferring the copy avoids ~1280 synchronisation points.

    A variable-length sampler extends its canvas block by block, so early steps are narrower
    than later ones. They are padded on the right. The padded columns are never read, because
    `record.record` uses only the positions listed in `cols`.
    """
    w = max(s.shape[-1] for s in steps)
    if any(s.shape[-1] != w for s in steps):
        steps = [torch.nn.functional.pad(s, (0, w - s.shape[-1])) for s in steps]
    return torch.stack(steps).cpu().numpy()


@torch.no_grad()
def gather_prob(logits, idx):
    """P(idx) under softmax(logits) in float64, without materialising the distribution.

    The LLaDA reference code computes the full [B, L, V] float64 softmax and reads one entry
    per position. At a 126k vocabulary this takes 279 MB per row and ~4.5 GB at batch 16. This
    function performs the same arithmetic in the same dtype on chunks of positions.
    """
    flat_idx = idx.reshape(-1, 1).long()
    out, i = [], 0
    for chunk in _rows(logits):
        n = chunk.shape[0]
        probs = torch.softmax(chunk.to(torch.float64), dim=-1)
        out.append(probs.gather(-1, flat_idx[i : i + n]).squeeze(-1))
        i += n
    return torch.cat(out).reshape(idx.shape)


def gen_state(x, P):
    """The canvas without the prompt, [B, G] int32, on the device.

    The `.clone()` is required. `.to()` returns the input unchanged if the canvas is already
    int32, and the torch samplers modify the canvas in place, so without the copy every
    recorded step would alias the final canvas.
    """
    return x[:, P:].to(torch.int32).clone()


def register_default_rope():
    """Register the "default" rope entry expected by the checkpoints' remote code.

    transformers 4.53 provided a "default" key in ROPE_INIT_FUNCTIONS. Version 5.x computes
    the unscaled case inline, and construction fails with KeyError('default'). This function
    restores the formula transformers uses for that case (modeling_rope_utils.py:183).

    The registry is process-global, and `PreTrainedModel._init_weights` prefers it over a
    rotary's own `compute_default_rope_parameters`. The entry thus affects every "default"
    model loaded afterwards and must implement the general formula, including
    `partial_rotary_factor`: LLaDA2.1 rotates half of each head, and a full-width entry would
    cause a shape mismatch if Dream had been loaded in the same process.
    """
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    if "default" in ROPE_INIT_FUNCTIONS:
        return

    def default(config, device=None, seq_len=None, **kwargs):
        params = getattr(config, "rope_parameters", None) or {}
        base = getattr(config, "rope_theta", None) or params.get("rope_theta", 10000.0)
        factor = (getattr(config, "partial_rotary_factor", None)
                  or params.get("partial_rotary_factor", 1.0))
        head_dim = (getattr(config, "head_dim", None)
                    or config.hidden_size // config.num_attention_heads)
        dim = int(head_dim * factor)
        idx = torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
        return 1.0 / (base ** (idx / dim)), 1.0

    ROPE_INIT_FUNCTIONS["default"] = default
