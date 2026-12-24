"""Build the `[C, tau, position]` arrays and align them with the signal table.

The curves in `FEATURE_SETS["signals + curves"]` are averaged over positions; the arrays built
here retain the position axis. Tasks, length strata and metrics come from
`src/signals/classify.py`.

Reading a full run takes several minutes, so the arrays are cached next to the run. The cache
key contains all settings that affect them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.inference.posterior import PosteriorTensor, trajectory_paths
from src.probe import tensors
from src.signals import catalog, pipeline

CACHE_VERSION = 3


def _cache_path(run_dir: Path, pos: int, n: int) -> Path:
    # `n` is the number of trajectories, so that a cache built from an incomplete run is not
    # reused after the run has grown.
    key = f"v{CACHE_VERSION}-c{catalog.CATALOG_VERSION}-g{catalog.GRID}-p{pos}-n{n}"
    return run_dir / f"probe_arrays.{key}.npz"


def arrays(run_dir, *, pos: int = tensors.POS, limit: int | None = None,
           cache: bool = True, progress: bool = True):
    """`(ids, X)` for every trajectory in the run that has a temporal shape.

    Trajectories in which no column's window spans two steps are omitted, and their number is
    printed. They are not padded with zeros, because zero represents a confident, low-entropy
    prediction on these channels.
    """
    run_dir = Path(run_dir)
    paths = trajectory_paths(run_dir)
    if not paths:
        raise FileNotFoundError(f"{run_dir / 'traj'} holds no trajectories")
    cache_path = _cache_path(run_dir, pos, len(paths))
    if cache and limit is None and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            if progress:
                print(f"arrays from cache: {cache_path.name}")
            return d["ids"], d["X"]

    run = pipeline.manifest(run_dir) if (run_dir / "manifest.json").exists() else None
    ids, out, dropped = [], [], 0
    for i, path in enumerate(paths[:limit]):
        # Loading errors, e.g. a schema mismatch, are raised and not counted as `dropped`.
        tensor = PosteriorTensor.load(path)
        arr = tensors.to_array(tensor, pos=pos, run=run)
        if arr is None:
            dropped += 1
            continue
        ids.append(tensor.prompt_id)
        out.append(arr)
        if progress and (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(paths[:limit])}")
    ids, X = np.array(ids), np.stack(out)
    if progress and dropped:
        print(f"{dropped} trajectories have no shape and were left out")
    if cache and limit is None:
        np.savez_compressed(cache_path, ids=ids, X=X)
    return ids, X


def align(df, ids: np.ndarray, X: np.ndarray):
    """`(sub, Xa)`: the rows of the frame that have an array, and the arrays in that order.

    `df` is `classify.feature_frame(...)`. Rows are matched by `id`, because `arrays` omits
    trajectories without a shape and the orders can differ.
    """
    where = {pid: i for i, pid in enumerate(ids)}
    take = np.array([where.get(pid, -1) for pid in df["id"]])
    keep = take >= 0
    return df[keep], X[take[keep]]
