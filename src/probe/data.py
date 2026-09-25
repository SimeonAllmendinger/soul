"""Build the `[C, tau, position]` arrays and line them up with the stage-4 frame.

Stage 4's classifier already feeds a trajectory to a model -- `FEATURE_SETS["signals +
curves"]` carries `catalog.CURVES` at 21 points each. But those curves are
`catalog.curve`: `position_curves` **averaged over positions**. The P axis is gone by the
time a model sees them, so "uncertainty concentrated at the head of the answer" and
"uncertainty spread evenly" arrive identical.

That collapse is the one thing the probe undoes. Everything else -- the tasks, the length
strata, the metric, the leave-one-source-out -- is `src/signals/classify.py`'s and is used
from there rather than rebuilt, so a CNN row and a gradient-boosting row in the same table
mean the same thing.

Reading 5336 compressed trajectories takes a couple of minutes, so arrays are cached beside
the run and keyed on the settings that would change them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.inference.posterior import PosteriorTensor, trajectory_paths
from src.probe import tensors
from src.signals import catalog, pipeline

CACHE_VERSION = 3


def _cache_path(run_dir: Path, pos: int, n: int) -> Path:
    # `n`, the trajectory count, because a run grows: without it a cache built from the
    # first shards would be served for the whole run.
    key = f"v{CACHE_VERSION}-c{catalog.CATALOG_VERSION}-g{catalog.GRID}-p{pos}-n{n}"
    return run_dir / f"probe_arrays.{key}.npz"


def arrays(run_dir, *, pos: int = tensors.POS, limit: int | None = None,
           cache: bool = True, progress: bool = True):
    """`(ids, X)` for every trajectory in the run that has a shape.

    A trajectory where no column's window spans two steps has no shape and is left out
    rather than padded -- zeros would enter a batch as a confident, low-entropy reading,
    which is a claim the run never made. The count of those is printed.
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
        # A file that does not load is not a trajectory without a shape, and is not counted
        # as one: a schema mismatch would otherwise empty the whole run into `dropped`.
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
    """`(sub, Xa)`: the frame's rows that have an array, and those arrays in its row order.

    `df` is `classify.feature_frame(...)`. Alignment is by `id`, never by position: the
    array build drops shapeless trajectories, so the two orders agree only by accident.
    """
    where = {pid: i for i, pid in enumerate(ids)}
    take = np.array([where.get(pid, -1) for pid in df["id"]])
    keep = take >= 0
    return df[keep], X[take[keep]]
