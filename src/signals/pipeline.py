"""One run in, one labeled signal table out.

    compute_run    results/<run>/traj/*.npz     -> DataFrame (one row per prompt) + curves
    save / load    results/<run>/signal_table.jsonl and signal_curves.npz, the cache
    merge_labels   + data/processed/dataset.jsonl, joined by id
    build          all three: recompute only when the cache is stale

What is cached is the signals alone, never the join. Labels move -- a relabel, an
adjudication, a rarity pass -- and a merged file on disk would silently go stale the
moment they do; the join itself costs milliseconds. This is the same split
`src.inference.features` makes by joining labels at signal time.

A cache is stale when it was written under another `CATALOG_VERSION`, or when the set of
trajectories on disk has changed since.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.posterior import PosteriorTensor, trajectory_paths

from . import catalog

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "soul.jsonl"

TABLE = "signal_table.jsonl"
CURVES = "signal_curves.npz"

#: Identity columns carried from the tensor; everything else in the table is a signal or
#: a covariate from `catalog`.
IDENTITY = ("id", "model_id", "decoding_key", "record_schema", "answer")


@dataclass
class SignalSet:
    """A run's signals, labeled. `curves[name]` is [N, GRID], row-aligned with `table`."""

    table: pd.DataFrame
    curves: dict[str, np.ndarray]
    tau: np.ndarray
    run_dir: Path

    def curve_frame(self, name: str, by: str) -> pd.DataFrame:
        """Long form of one curve, for plotting: columns `by`, `tau`, `value`."""
        c = self.curves[name]
        long = pd.DataFrame(c, columns=self.tau).assign(**{by: self.table[by].to_numpy()})
        return long.melt(id_vars=by, var_name="tau", value_name="value").dropna()


def archived(run_dir) -> bool:
    """True when a run's trajectories have been moved off disk (to a tar in archival storage, say)
    and only its cached signal table is left. `build` then serves the cache as it stands."""
    traj = Path(run_dir) / "traj"
    return not traj.is_dir() or next(traj.glob("*.npz"), None) is None


def _paths(run_dir: Path) -> list[Path]:
    paths = trajectory_paths(run_dir)
    if not paths:
        raise FileNotFoundError(f"{run_dir / 'traj'} holds no trajectories")
    return paths


def compute_run(run_dir, *, limit: int | None = None, progress: bool = True):
    """(table, curves) for every trajectory in `run_dir`. One tensor resident at a time.

    The manifest travels with every tensor: a masked sampler's normalized time is its block
    schedule, which is stated once per run rather than per trajectory (`catalog.windows`).
    """
    run_dir = Path(run_dir)
    paths = _paths(run_dir)[:limit]
    run = manifest(run_dir) if (run_dir / "manifest.json").exists() else None
    rows = []
    curves = {name: np.full((len(paths), catalog.GRID), np.nan) for name in catalog.CURVES}
    for i, path in enumerate(paths):
        tensor = PosteriorTensor.load(path)
        sig, cur = catalog.compute(tensor, run)
        rows.append({"id": tensor.prompt_id, "model_id": tensor.model_id,
                     "decoding_key": tensor.decoding_key, "record_schema": tensor.record_schema,
                     "answer": tensor.answer, **sig})
        for name, c in cur.items():
            if c is not None:
                curves[name][i] = c
        if progress and (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(paths)}")
    table = pd.DataFrame(rows)
    if table["id"].duplicated().any():
        raise ValueError(f"{run_dir}: duplicate prompt ids in traj/")
    return table, curves


def save(run_dir, table: pd.DataFrame, curves: dict[str, np.ndarray]) -> None:
    run_dir = Path(run_dir)
    table.to_json(run_dir / TABLE, orient="records", lines=True, force_ascii=False)
    np.savez_compressed(run_dir / CURVES, ids=table["id"].to_numpy(dtype=str),
                        tau=catalog.TAU, catalog_version=catalog.CATALOG_VERSION,
                        n_traj=len(_paths(run_dir)), **curves)


def _cached(run_dir: Path):
    """(table, curves) from disk, or None when missing or stale."""
    if not (run_dir / TABLE).exists() or not (run_dir / CURVES).exists():
        return None
    with np.load(run_dir / CURVES, allow_pickle=False) as d:
        if int(d["catalog_version"]) != catalog.CATALOG_VERSION:
            return None
        # An archived run has no traj/ left to recount, and the table is then the only copy
        # of its signals: trust it rather than fail, since nothing on disk can contradict it.
        # A traj/ that is present still has to match, which is what catches a grown run.
        if archived(run_dir):
            pass
        elif int(d["n_traj"]) != len(_paths(run_dir)):
            return None
        ids = d["ids"]
        curves = {name: d[name] for name in catalog.CURVES}
    table = pd.read_json(run_dir / TABLE, orient="records", lines=True, dtype=False)
    if not np.array_equal(table["id"].to_numpy(dtype=str), ids):
        return None
    return table, curves


def merge_labels(table: pd.DataFrame, dataset=DEFAULT_DATASET) -> pd.DataFrame:
    """Left-join `soul.jsonl` onto the signal table by id, keeping row order.

    Every trajectory keeps its row; `labeled` says whether a label row was found. A label
    column that collides with a signal-table column is an error, not a suffix: it would
    mean a model-side quantity leaked into the labels (the paper, Section 3: no model-side quantity is a label).
    """
    labels = pd.read_json(dataset, orient="records", lines=True, dtype=False)
    if labels["id"].duplicated().any():
        raise ValueError(f"{dataset}: duplicate ids")
    clash = (set(labels.columns) & set(table.columns)) - {"id"}
    if clash:
        raise ValueError(f"label columns collide with signal columns: {sorted(clash)}")
    merged = table.merge(labels, on="id", how="left", validate="one_to_one", indicator=True)
    merged["labeled"] = merged.pop("_merge").eq("both")
    return merged


def build(run_dir, dataset=DEFAULT_DATASET, *, force: bool = False,
          progress: bool = True) -> SignalSet:
    """The whole pipeline: cached signals if current, else recompute and cache; then join."""
    run_dir = Path(run_dir)
    got = None if force else _cached(run_dir)
    if got is None:
        if progress:
            print(f"computing signals for {run_dir.name} ...")
        got = compute_run(run_dir, progress=progress)
        save(run_dir, *got)
    table, curves = got
    return SignalSet(merge_labels(table, dataset), curves, catalog.TAU, run_dir)


def manifest(run_dir) -> dict:
    return json.loads((Path(run_dir) / "manifest.json").read_text())
