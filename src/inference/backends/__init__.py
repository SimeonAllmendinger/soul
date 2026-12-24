"""Framework-specific parts of the recorder.

`record.py` implements the loop, the resume logic and the file format. A backend converts a
step's logits into the arrays `posterior` consumes and reports memory use.

Each backend module provides:

    prepare(model)                 make the model ready to run (eval mode, realise params)
    mem_gb()                       memory in GB, peak where the framework tracks one
    prompt_array(chat, device)     [1, L] token ids in the framework's own array type
    reduce_step(logits, P)         -> [4, B, G] float32, the planes in PosteriorTensor.PLANES order
    gen_state(x, P)                -> [B, G] int32, the canvas without the prompt
    to_host(steps)                 -> [T, ...] numpy, one transfer for a whole trajectory

`reduce_step` and `gen_state` return arrays on the model's device. Only `to_host` copies to
the host: every copy is a synchronisation point, and per-step copies would stall the GPU
queue. A 256-step trajectory occupies about one megabyte on the device.

`argmax_id` is stored in the float32 stack so that the four planes share one transfer. This
is exact for vocabularies below 2**24, which both backends assert.

An adapter selects its backend with a module-level `BACKEND`; the default is MLX.
"""

import importlib

BACKENDS = {"mlx": "src.inference.backends.mlx", "torch": "src.inference.backends.torch"}


def load(name):
    try:
        return importlib.import_module(BACKENDS[name])
    except KeyError:
        raise ValueError(f"unknown backend {name!r}; known: {sorted(BACKENDS)}") from None
