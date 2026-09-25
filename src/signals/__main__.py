"""`python -m src.signals RUN_DIR [...]` - compute (or refresh) a run's signal table."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import catalog, pipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.signals", description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path, help="run directories holding traj/")
    ap.add_argument("--dataset", type=Path, default=pipeline.DEFAULT_DATASET)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    args = ap.parse_args(argv)

    for run_dir in args.runs:
        s = pipeline.build(run_dir, args.dataset, force=args.force)
        t = s.table
        print(f"\n== {run_dir.name}: {len(t)} trajectories, {int(t['labeled'].sum())} labeled")
        print(f"   {run_dir / pipeline.TABLE}\n   {run_dir / pipeline.CURVES}")
        missing = {n: int(t[n].isna().sum()) for n in catalog.SIGNAL_NAMES if t[n].isna().any()}
        if missing:
            print("   null counts: " + ", ".join(f"{k}={v}" for k, v in missing.items()))
        if "grid_cell" in t:
            print("   grid cells: " + ", ".join(
                f"{k}={v}" for k, v in t["grid_cell"].value_counts().items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
