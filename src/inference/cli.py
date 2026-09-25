"""`python -m src.inference` - generate trajectories, then extract signals from them.

Two subcommands, split by whether they need the model's weights resident:

    record    load the dLLM, generate, store the posterior tensor                 (minutes/prompt)
    signals   turn stored trajectories into scalar signals              (seconds/run)

Splitting them is what makes a new signal cheap: `signals` re-runs over trajectories
already on disk, so generation is never repeated.

`status` prices a record run without loading a model.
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
    # Not a decoding flag, so deliberately not routed through _sampling(): it must not
    # reach SamplingParams and therefore cannot enter decoding_key. Tuning it does not
    # make a directory of trajectories stale.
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

    # One count, not two: --take cuts the prompt set, so there is no pair of flags to
    # combine and no way for one of them to win silently.
    for q in (rec, st):
        q.add_argument("--take", type=int, metavar="N", help="stop after N prompts")
        # A slice of the batch grid, so it lands after --take and after the batches are
        # formed: `--take 5336 --shard 3/8` is every eighth *batch* of the first 5336
        # prompts. Like --batch-size this is execution, not decoding policy, so it does
        # not reach SamplingParams and cannot enter decoding_key.
        q.add_argument("--shard", type=record.shard_spec, metavar="I/N",
                       help="record the Ith of N disjoint slices, so N jobs can share "
                            "one run directory")

    # Decoding policy. An independent variable, not a nuisance parameter, so every run
    # records what it used in manifest.json. Each sampler declares its own knobs as
    # dataclass fields and _sampling() passes on only the ones it actually has, so a flag
    # meant for another sampler is ignored rather than raising.
    #   dgemma   : gen-length steps entropy-bound
    #   gemma4   : gen-length
    #   dream    : gen-length steps temperature top-p alg alg-temp
    #   nemotron : gen-length block-length threshold temperature
    #   llada21  : gen-length block-length threshold editing-threshold max-post-steps temperature
    #
    # Every default here is None, and that is the point: the number a flag falls back to
    # belongs to the sampler, not to argparse. DiffusionGemma wants a 256-slot canvas and
    # LLaDA a 64-slot one, so a shared numeric default would silently overrule whichever
    # sampler disagreed with it. Only a flag actually passed reaches SamplingParams --
    # See _sampling.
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
    """Only the knobs this sampler declares, and only the ones actually passed.

    Two filters, for two different reasons. Samplers disagree on which parameters exist,
    so passing every flag would raise a TypeError on the first mismatch. And a flag left
    alone must not reach SamplingParams at all, or argparse's default would overwrite the
    sampler's own -- which is how `--sampler diffusiongemma` used to record a 64-slot
    canvas while its dataclass, its docs and its cost table all said 256.
    """
    fields = {f.name for f in dataclasses.fields(record.adapter(args.sampler).SamplingParams)}
    have = {
        "gen_length": args.gen_length,
        "steps": args.steps,
        "steps_per_block": args.steps_per_block,
        "block_length": args.block_length,
        "sub_block_length": args.sub_block_length,
        "threshold": args.threshold,
        "editing_threshold": args.editing_threshold,
        "max_post_steps": args.max_post_steps,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "remasking": args.remasking,
        "entropy_bound": args.entropy_bound,
        "alg": args.alg,
        "alg_temp": args.alg_temp,
    }
    return {k: v for k, v in have.items() if k in fields and v is not None}


def _model_id(args):
    """Each adapter names its own default, so `--sampler X` cannot silently load Y's
    weights. Resolved after parsing rather than at import, which also keeps the CLI
    importable where a given framework is not installed."""
    return args.model_id or record.adapter(args.sampler).DEFAULT_MODEL_ID


def _prompts(args):
    """Where the questions come from; overridable with --prompts."""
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
        # The resolved sampling parameters, not the flags: the defaults live in each
        # sampler now, so this is the only place they are visible without loading one.
        # The whole directory, whatever `--shard` says. A shard is a slice of the batch
        # grid, which is cut from tokenised lengths -- so `status`, which loads no model,
        # cannot say which prompts a given shard would take. What it can say is what the
        # directory holds, and that is the same answer for every job sharing it.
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
        # ValueError alongside them: `run` raises it for a batch size the chosen sampler
        # cannot honour, which is a flag mistake like the others and not a bug to traceback.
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
