"""The `rws` command line."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from . import __version__
from .judge import BudgetExceeded
from .readwise import ReadwiseClient, ReadwiseError
from .settings import DEFAULT_LABEL_TAGS, DEFAULT_LOCATIONS, DEFAULT_PREDICTION_PREFIX, Paths

EPILOG = """environment:
  READWISE_ACCESS_TOKEN  required; get one at https://readwise.io/access_token
  ANTHROPIC_API_KEY      required unless --no-llm
  RWS_DATA_DIR           keep everything in this one folder instead of the XDG directories
  XDG_DATA_HOME          the model goes in $XDG_DATA_HOME/rws (default ~/.local/share/rws)
  XDG_STATE_HOME         judgements and predictions go in $XDG_STATE_HOME/rws (default ~/.local/state/rws)
  XDG_CACHE_HOME         downloads and embeddings go in $XDG_CACHE_HOME/rws (default ~/.cache/rws)"""


class UsageError(Exception):
    pass


def _locations(value: str) -> list[str]:
    locs = [x.strip() for x in value.split(",") if x.strip()]
    valid = {"new", "later", "shortlist", "archive", "feed"}
    bad = [x for x in locs if x not in valid]
    if bad or not locs:
        raise argparse.ArgumentTypeError(f"locations must be among {', '.join(sorted(valid))}")
    return locs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rws",
        description="Learn how you rate Readwise Reader documents, and predict it for the ones you haven't read.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="keep everything in this one folder (default: $RWS_DATA_DIR, else the XDG directories)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, spend: float) -> None:
        sp.add_argument("--no-llm", action="store_true", help="don't call Claude: content and length only, no cost")
        sp.add_argument(
            "--max-spend", type=float, default=spend, help=f"Claude spending cap for this run, USD (default {spend:g})"
        )
        sp.add_argument("--cached", action="store_true", help="reuse earlier Readwise downloads instead of refreshing")

    t = sub.add_parser("train", help="fit a scorer on the documents you've rated")
    for name in ("low", "medium", "high"):
        t.add_argument(
            f"--{name}-tag",
            default=DEFAULT_LABEL_TAGS[name],
            help=f"tag for a {name} rating (default {DEFAULT_LABEL_TAGS[name]})",
        )
    common(t, 10.0)

    def predict(name: str, help: str, prefix: str, prefix_help: str) -> argparse.ArgumentParser:
        """A predict-* command: dry run unless --apply, Claude unless --no-llm."""
        sp = sub.add_parser(name, help=help)
        sp.add_argument(
            "--locations",
            type=_locations,
            default=list(DEFAULT_LOCATIONS),
            help="comma-separated Reader locations (default later)",
        )
        sp.add_argument("--prefix", default=prefix, help=f"{prefix_help} (default {prefix})")
        sp.add_argument("--apply", action="store_true", help="write the tags to Reader (default: dry run)")
        sp.add_argument("--limit", type=int, default=0, help="with --apply, change at most this many documents")
        common(sp, 5.0)
        return sp

    s = predict(
        "predict-score",
        "predict a rating for unrated documents and optionally tag them",
        DEFAULT_PREDICTION_PREFIX,
        "prediction tags are <prefix>low|medium|high",
    )
    s.add_argument("--rescore", action="store_true", help="also score documents that already have a prediction tag")
    predict(
        "predict-topics",
        "predict topic tags for documents that have none and optionally tag them",
        "topic-",
        "topic tags start with this",
    )

    return p


def _client(paths: Paths) -> ReadwiseClient:
    token = os.environ.get("READWISE_ACCESS_TOKEN", "")
    if not token:
        raise UsageError("READWISE_ACCESS_TOKEN is not set; get a token at https://readwise.io/access_token")
    return ReadwiseClient(token, cache_dir=paths.raw)


def _need_anthropic(args) -> None:
    if not args.no_llm and not os.environ.get("ANTHROPIC_API_KEY"):
        raise UsageError("ANTHROPIC_API_KEY is not set; set it or pass --no-llm")


def _context(paths: Paths):
    from .pipeline import Context

    return Context(paths=paths, client=_client(paths))


def cmd_train(args, paths: Paths) -> None:
    from .pipeline import train

    _need_anthropic(args)
    tags = {"low": args.low_tag, "medium": args.medium_tag, "high": args.high_tag}
    bundle = train(_context(paths), tags, use_llm=not args.no_llm, max_spend=args.max_spend, refresh=not args.cached)
    print(f"\nSaved the model to {paths.model}")
    print("Cross-validated AUC (0.5 is chance; 1 is perfect):")
    for name, v in (("content + length", bundle.fallback), ("content + length + Claude", bundle.full)):
        if v is not None:
            print(f"  {name:28s} high vs rest {v.cv['auc_high']:.3f}   low vs rest {v.cv['auc_low']:.3f}")


def _write_tags(ctx, args, plan: Callable[[], list[dict]]) -> None:
    """Write the planned tag updates with --apply; otherwise say it was a dry run."""
    if not args.apply:
        print("\nDry run: nothing was written to Reader. Re-run with --apply to tag.")
        return
    updates = plan()
    if args.limit:
        updates = updates[: args.limit]
    print(f"{len(updates)} documents need a tag change")
    ctx.client.set_tags(updates)


def cmd_predict_score(args, paths: Paths) -> None:
    from .model import ScorerBundle
    from .pipeline import current_tags, plan_tag_updates, prediction_tags, score

    if not paths.model.exists():
        raise UsageError(f"no model at {paths.model}; run `rws train` first")
    bundle = ScorerBundle.load(paths.model)
    use_llm = not args.no_llm
    if use_llm and bundle.full is None:
        print("The model was trained with --no-llm, so Claude isn't used; run `rws train` to use it.")
        use_llm = False
    if use_llm:
        _need_anthropic(args)
    ctx = _context(paths)
    pred = score(
        ctx,
        bundle,
        args.locations,
        use_llm=use_llm,
        max_spend=args.max_spend,
        refresh=not args.cached,
        prefix=args.prefix,
        rescore=args.rescore,
    )
    if pred.empty:
        return
    names = prediction_tags(args.prefix)
    print(f"\nWrote {paths.predictions}")
    print(pred.assign(tag=pred["band"].map(names))["tag"].value_counts().to_string())
    label_tags = set(bundle.label_tags.values())
    _write_tags(ctx, args, lambda: plan_tag_updates(pred, current_tags(ctx, args.locations), label_tags, args.prefix))


def cmd_predict_topics(args, paths: Paths) -> None:
    from .pipeline import current_tags
    from .topics import plan_topic_updates, suggest

    _need_anthropic(args)
    ctx = _context(paths)
    pred = suggest(
        ctx, args.locations, args.prefix, use_llm=not args.no_llm, max_spend=args.max_spend, refresh=not args.cached
    )
    if pred.empty:
        return
    print(f"\nWrote {paths.topic_predictions}")
    print(pd.Series([t for ts in pred["topics"] for t in ts]).value_counts().to_string())
    _write_tags(ctx, args, lambda: plan_topic_updates(pred, current_tags(ctx, args.locations), args.prefix))


COMMANDS = {"train": cmd_train, "predict-score": cmd_predict_score, "predict-topics": cmd_predict_topics}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = Paths.under(args.data_dir) if args.data_dir else Paths.default()
    try:
        COMMANDS[args.command](args, paths)
    except (UsageError, ReadwiseError, BudgetExceeded, ValueError) as e:
        print(f"rws: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nrws: interrupted; downloads and results so far are kept", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
