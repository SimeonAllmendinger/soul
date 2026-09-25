"""Framework-specific halves of the recorder.

`record.py` owns the loop, the resume logic and the file format. A backend owns only the
tensor work that cannot be written once: turning a step's logits into the numpy arrays
`posterior` consumes, and reporting memory use.

Each backend module provides:

    prepare(model)                 make the model ready to run (eval mode, realise params)
    mem_gb()                       memory in GB, peak where the framework tracks one
    prompt_array(chat, device)     [1, L] token ids in the framework's own array type
    reduce_step(logits, P)         -> [4, B, G] float32, the planes in PosteriorTensor.PLANES order
    gen_state(x, P)                -> [B, G] int32, the canvas without the prompt
    to_host(steps)                 -> [T, ...] numpy, one transfer for a whole trajectory

`reduce_step` and `gen_state` stay in the framework's own array type, on whatever device
the model is on. Nothing crosses to the host until `to_host`, which is the point: a step's
planes are a few kilobytes, but each copy is a synchronisation point, and paying five of
them per step stops the CPU queueing the next step's kernels while the GPU is still busy.
A whole 256-step trajectory is about a megabyte, so holding it costs nothing.

`argmax_id` travels inside the float32 stack rather than as its own integer array, which is
what lets the four planes share one transfer. Exact below a vocabulary of 2**24, which both
backends assert rather than assume.

An adapter names its backend with a module-level `BACKEND`; anything that does not say
gets MLX, which is what LLaDA has always used.
"""

import importlib

BACKENDS = {"mlx": "src.inference.backends.mlx", "torch": "src.inference.backends.torch"}


def load(name):
    try:
        return importlib.import_module(BACKENDS[name])
    except KeyError:
        raise ValueError(f"unknown backend {name!r}; known: {sorted(BACKENDS)}") from None
