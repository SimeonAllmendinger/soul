"""`python -m src.inference`: record trajectories and extract signals from them.

The two main subcommands differ in whether they need the model weights:

    record    load the dLLM, generate, store the posterior tensor                 (minutes/prompt)
    signals   turn stored trajectories into scalar signals              (seconds/run)

`signals` operates on stored trajectories, so adding a signal does not require generation.
`status` reports what a record run would do, without loading a model.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from . import features, posterior, record

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS = REPO_ROOT / "data" / "soul.jsonl"
DEFAULT_RESULTS = REPO_ROOT / "results"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.inference")
    sub = parser.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="generate and store one trajectory per prompt")
    rec.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS,
                     help=f"default {DEFAULT_PROMPTS.name}")
    rec.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    rec.add_argument("--run-id", required=True, help="names the output directory under results/")
    rec.add_argument("--model-id", help="defaults to the chosen sampler's own model")
    rec.add_argument("--sampler", default="diffusiongemma", choices=sorted(record.SAMPLERS))
    rec.add_argument("--device", help="torch backends only: cuda, mps or cpu. "
                                      "Default picks the best available.")
    # An execution parameter, not a decoding parameter. It bypasses _sampling() and does not
    # enter decoding_key, so changing it does not invalidate recorded trajectories.
    rec.add_argument("--batch-size", type=int, default=1, metavar="N",
                     help="record N prompts per forward pass; only some samplers can")

    rec.add_argument("--redo", nargs="?", const="stale", choices=["stale", "all"],
                     help="re-record trajectories that no longer match this code or "
                          "these flags; 'all' re-records current ones too")

    st = sub.add_parser("status", help="what a record run would do; loads no model")
    st.add_argument("run_dir", type=Path, nargs="?")
    st.add_argument("--run-id")
    st.add_argument("--prompts", type=Path)
    st.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    st.add_argument("--model-id")
    st.add_argument("--sampler", default="diffusiongemma", choices=sorted(record.SAMPLERS))

    # --take is the only flag that restricts the prompt set.
    for q in (rec, st):
        q.add_argument("--take", type=int, metavar="N", help="stop after N prompts")
        # Applied to the batch grid, after --take: `--take 5336 --shard 3/8` selects every
        # eighth batch of the first 5336 prompts. Like --batch-size it is an execution
        # parameter and does not enter decoding_key.
        q.add_argument("--shard", type=record.shard_spec, metavar="I/N",
                       help="record the Ith of N disjoint slices, so N jobs can share "
                            "one run directory")

    # Decoding policy, recorded in manifest.json for every run. Each sampler declares its
    # parameters as dataclass fields; _sampling() forwards only those, so flags that belong to
    # another sampler are ignored.
    #   dgemma   : gen-length steps entropy-bound
    #   gemma4   : gen-length
    #   dream    : gen-length steps temperature top-p alg alg-temp
    #   nemotron : gen-length block-length threshold temperature
    #   llada21  : gen-length block-length threshold editing-threshold max-post-steps temperature
    #
    # All defaults are None here because the sampler defines them. A shared numeric default
    # would override samplers with a different canvas length.
    for q in (rec, st):
        q.add_argument("--gen-length", type=int,
                       help="P, the answer canvas; a ceiling for diffusiongemma and gemma4")
        q.add_argument("--block-length", type=int,
                       help="nemotron and llada21: the block a step denoises")
        q.add_argument("--temperature", type=float)
        q.add_argument("--steps", type=int,
                       help="dream: T. diffusiongemma: max steps per canvas")
        q.add_argument("--threshold", type=float,
                       help="nemotron and llada21: confidence to commit a masked slot")
        q.add_argument("--editing-threshold", type=float,
                       help="llada21 only: confidence to rewrite a slot already "
                            "written; 0 rewrites on any change, above 1 never rewrites")
        q.add_argument("--max-post-steps", type=int,
                       help="llada21 only: refinement passes after a block holds "
                            "no masks")
        q.add_argument("--top-p", type=float,
                       help="dream only: nucleus, which also truncates the distribution "
                            "the reveal order is ranked on")
        q.add_argument("--alg", choices=["origin", "maskgit_plus", "topk_margin", "entropy"],
                       help="dream only: how a step picks which positions to unmask")
        q.add_argument("--alg-temp", type=float,
                       help="dream only: 0 ranks those positions deterministically")
        q.add_argument("--entropy-bound", type=float, help="diffusiongemma only; "
                       "default keeps the checkpoint's own")

    sig = sub.add_parser("signals", help="compute signals from stored trajectories")
    sig.add_argument("run_dir", type=Path, nargs="?",
                     help="results/<run-id>; or pass --run-id")
    sig.add_argument("--run-id")
    sig.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    sig.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS,
                     help="the benchmark, joined by id; absent means unlabelled rows")

    return parser


def _sampling(args):
    """The sampling flags that this sampler declares and that were passed explicitly.

    Undeclared parameters would raise a TypeError in SamplingParams. Flags left at None are
    dropped so that the sampler's own defaults apply.
    """
    fields = {f.name for f in dataclasses.fields(record.adapter(args.sampler).SamplingParams)}
    have = {
        "gen_length": args.gen_length,
        "steps": args.steps,
        "block_length": args.block_length,
        "threshold": args.threshold,
        "editing_threshold": args.editing_threshold,
        "max_post_steps": args.max_post_steps,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "entropy_bound": args.entropy_bound,
        "alg": args.alg,
        "alg_temp": args.alg_temp,
    }
    return {k: v for k, v in have.items() if k in fields and v is not None}


def _model_id(args):
    """The given model id, or the adapter's default. Resolved after parsing, so the CLI can be
    imported without the adapter's framework installed."""
    return args.model_id or record.adapter(args.sampler).DEFAULT_MODEL_ID


def _prompts(args):
    """Path of the prompt file."""
    return args.prompts or DEFAULT_PROMPTS


def _run_dir(args):
    if args.run_dir:
        return args.run_dir
    if getattr(args, "run_id", None):
        return args.results / args.run_id
    _parser().error(f"{args.command} needs a run directory or --run-id")


def main(argv=None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "status":
        out_dir = _run_dir(args)
        try:
            params, key, prompts, current, stale, missing, seconds = record.plan(
                _prompts(args), out_dir, model_id=_model_id(args), sampler=args.sampler,
                sampling=_sampling(args),
                take=args.take,
            )
        except record.MissingPrompts as exc:
            print(exc, file=sys.stderr)
            return 2
        # Print the resolved sampling parameters, including the sampler's defaults.
        # The counts cover the whole directory regardless of `--shard`: shards are slices of
        # the batch grid, which requires tokenised lengths and hence the tokenizer.
        print(f"{out_dir}  decoding {key}"
              + (f"  ({args.shard[1]} shards)" if args.shard else ""))
        print("  " + "  ".join(f"{k}={v}" for k, v in vars(params).items()))
        print(f"  {len(current):4d}  current")
        print(f"  {len(missing):4d}  missing")
        print(f"  {len(stale):4d}  stale")
        if stale:
            print(record.describe(stale, seconds))
        return 0

    if args.command == "record":
        try:
            record.run(
                _prompts(args),
                args.results / args.run_id,
                model_id=_model_id(args),
                sampler=args.sampler,
                sampling=_sampling(args),
                take=args.take,
                shard=args.shard,
                device=args.device,
                redo=args.redo,
                batch_size=args.batch_size,
            )
        # `run` raises ValueError for a batch size the sampler does not support.
        except (record.StaleTrajectories, record.MissingPrompts, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 2
        return 0

    try:
        features.run(_run_dir(args), args.prompts)
    except (posterior.Malformed, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0
