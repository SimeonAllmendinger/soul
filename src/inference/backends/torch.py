"""Torch backend, for CUDA, MPS and CPU.

The module name shadows nothing: Python 3 resolves `import torch` absolutely, so it
reaches the real package rather than this file.
"""

import torch


def resolve_device(name=None):
    """cuda, then mps, then cpu, unless the caller names one."""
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
    """Peak allocation on CUDA. MPS exposes no peak counter, so that branch reports the
    current allocation instead, which is why the name does not promise a peak."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    if torch.backends.mps.is_available():
        return torch.mps.current_allocated_memory() / 1e9
    return 0.0


def prompt_array(chats, device=None, pad_id=0):
    """[B, L] left-padded token ids, and the attention mask that goes with them, or None.

    Left, not right. The generation region then begins at the same column in every row, so
    `P` stays one number and every `[:, P:]` slice in the recorder keeps working unchanged.
    Right-padding would put each row's answer at a different offset and turn every slice in
    this stage into per-row index arithmetic.

    The mask is `None` exactly when no row was padded -- which is always the case at batch
    one. That is deliberate and not an optimisation: attention takes a different SDPA path
    once a mask is passed, so handing it an all-ones mask would re-tile the matmuls and move
    the last bits of every logit for no reason at all.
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


# How many positions a full-vocabulary reduction may hold at once. At a 126k vocabulary a
# float64 row is about 1 MB, so this caps one temporary near half a gigabyte however many
# prompts share the step -- which is the whole point, since the unchunked version was the
# first thing to run out of memory once a batch grew. A 256-slot canvas at batch 16 is
# ~4600 rows, so it costs nine passes per step against the model's own several hundred
# kernel launches.
# ponytail: a fixed number, not a function of free VRAM. Lower it if a wider canvas OOMs.
CHUNK = 512


def _rows(logits):
    """`logits` flattened to [N, V], at most CHUNK rows at a time.

    The chunking runs along positions and never along the vocabulary. A vocabulary chunk
    would force a two-pass max/log-sum-exp and change the order the sum accumulates in; a
    row chunk runs the very same arithmetic on a slice, so each position's result is
    bit-identical to the unchunked one. That distinction is load-bearing here: these
    numbers decide which position a near-tie reveals.
    """
    flat = logits.reshape(-1, logits.shape[-1])
    for i in range(0, flat.shape[0], CHUNK):
        yield flat[i : i + CHUNK]


@torch.no_grad()
def reduce_step(logits, P):
    """One step's logits -> the four planes posterior needs, stacked and still on the device.

    [4, B, G] float32, in `PosteriorTensor.PLANES` order. All four are full-vocabulary reductions and
    must happen here: none can be rebuilt afterwards from anything the format keeps.
    float32 throughout, because a bf16 log-softmax loses enough precision to move the
    entropy in the third decimal.

    Nothing crosses to the host. A step's planes are a few kilobytes but the copy is a
    synchronisation point, and paying it four times a step stops the CPU queueing the next
    step's kernels while the GPU is still working. `to_host` pays it once per trajectory
    instead.

    `argmax_id` rides in the float32 stack rather than travelling as its own integer
    tensor, which is what lets all four share one transfer. Exact for any id below 2**24,
    asserted rather than assumed.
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
    """A trajectory's worth of per-step device tensors -> one numpy array, one transfer.

    The whole point of the deferral: [T, 4, B, G] float32 for the planes and [T, B, G]
    int32 for the canvas is about a megabyte for a 256-step trajectory, so holding it on
    the device until the run is over costs nothing and saves ~1280 stalls.

    Steps may be narrower than the widest one. A variable-length sampler grows its canvas a
    block at a time and only ever yields logits for the part that exists, so early steps
    are short. They are padded on the right to make one stack possible; those columns are
    never read, because `record.record` scatters only the positions the step named in
    `cols` and those are always within the step's own width.
    """
    w = max(s.shape[-1] for s in steps)
    if any(s.shape[-1] != w for s in steps):
        steps = [torch.nn.functional.pad(s, (0, w - s.shape[-1])) for s in steps]
    return torch.stack(steps).cpu().numpy()


@torch.no_grad()
def gather_prob(logits, idx):
    """P(idx) under softmax(logits), in float64, without materialising the distribution.

    The reference LLaDA code builds the whole [B, L, V] float64 softmax and then reads one
    entry per position out of it. At a 126k vocabulary that is 279 MB for a single row and
    ~4.5 GB once sixteen prompts share a step, which OOMs an A100 long before the matmuls
    need the room. Same dtype, same arithmetic, same near-tie behaviour -- one chunk of
    positions at a time.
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
    """The canvas without the prompt, [B, G] int32, still on the device.

    The trailing `.clone()` is load-bearing, and more so now that the result is held until
    the trajectory ends: `.to()` is a no-op on a canvas that is already int32, so without
    it this hands back a view of a canvas every torch sampler goes on to mutate in place.
    Every recorded step would end up holding the final canvas, silently.
    """
    return x[:, P:].to(torch.int32).clone()


def register_default_rope():
    """Re-add the "default" rope entry the checkpoint's remote code expects.

    transformers 4.53 carried a "default" key in ROPE_INIT_FUNCTIONS. 5.x dropped it and
    computes the unscaled case inline, so the model raises KeyError('default') on
    construction. This restores the same formula transformers still uses for that path
    (modeling_rope_utils.py:183).

    The registry is process-global, and `PreTrainedModel._init_weights` prefers it over a
    rotary's own `compute_default_rope_parameters`, so this entry recomputes `inv_freq` for
    every "default" model loaded afterwards, not just this one. It therefore has to be the
    general formula, `partial_rotary_factor` included: LLaDA2.1 rotates half its head, and
    a full-width entry fails its build on a shape mismatch once Dream has loaded in the
    same process.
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
