"""The `rws` command line."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .judge import BudgetExceeded, SpendLedger
from .readwise import ReadwiseClient, ReadwiseError
from .settings import DEFAULT_LABEL_TAGS, DEFAULT_LOCATIONS, DEFAULT_PREDICTION_PREFIX, Paths, default_data_dir

EPILOG = """environment:
  READWISE_ACCESS_TOKEN  required; get one at https://readwise.io/access_token
  ANTHROPIC_API_KEY      required unless --no-llm
  RWS_DATA_DIR           where rws keeps downloads, embeddings, judgements and the model"""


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
    p.add_argument("--data-dir", type=Path, default=None, help="default: $RWS_DATA_DIR or your user data folder")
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

    s = sub.add_parser("score", help="score unrated documents and optionally tag them")
    s.add_argument(
        "--locations",
        type=_locations,
        default=list(DEFAULT_LOCATIONS),
        help="comma-separated Reader locations (default later)",
    )
    s.add_argument(
        "--prefix",
        default=DEFAULT_PREDICTION_PREFIX,
        help="prediction tags are <prefix>low|medium|high (default pred-)",
    )
    s.add_argument("--apply", action="store_true", help="write the prediction tags to Reader (default: dry run)")
    s.add_argument("--limit", type=int, default=0, help="with --apply, change at most this many documents")
    s.add_argument("--rescore", action="store_true", help="also score documents that already have a prediction tag")
    common(s, 5.0)

    tp = sub.add_parser("topics", help="suggest topic tags for documents that have none")
    tp.add_argument(
        "--locations",
        type=_locations,
        default=list(DEFAULT_LOCATIONS),
        help="comma-separated Reader locations (default later)",
    )
    tp.add_argument("--prefix", default="topic-", help="topic tags start with this (default topic-)")
    tp.add_argument("--apply", action="store_true", help="add the topic tags in Reader (default: dry run)")
    tp.add_argument("--limit", type=int, default=0, help="with --apply, change at most this many documents")
    common(tp, 5.0)

    sub.add_parser("spend", help="show what rws has spent on Claude")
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


def cmd_score(args, paths: Paths) -> None:
    from .model import ScorerBundle
    from .pipeline import current_tags, plan_tag_updates, prediction_tags, score

    if not paths.model.exists():
        raise UsageError(f"no model at {paths.model}; run `rws train` first")
    bundle = ScorerBundle.load(paths.model)
    use_llm = not args.no_llm and bundle.full is not None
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
    if not args.apply:
        print("\nDry run: nothing was written to Reader. Re-run with --apply to tag.")
        return
    updates = plan_tag_updates(pred, current_tags(ctx, args.locations), set(bundle.label_tags.values()), args.prefix)
    if args.limit:
        updates = updates[: args.limit]
    print(f"{len(updates)} documents need a tag change")
    ctx.client.set_tags(updates)


def cmd_topics(args, paths: Paths) -> None:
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
    if not args.apply:
        print("\nDry run: nothing was written to Reader. Re-run with --apply to tag.")
        return
    updates = plan_topic_updates(pred, current_tags(ctx, args.locations), args.prefix)
    if args.limit:
        updates = updates[: args.limit]
    print(f"{len(updates)} documents need topic tags")
    ctx.client.set_tags(updates)


def cmd_spend(args, paths: Paths) -> None:
    ledger = SpendLedger(paths.spend).load()
    for e in ledger["entries"][-20:]:
        print(f"{e['ts']}  ${e['cost_usd']:8.4f}  {e['label']}")
    print(f"Total: ${ledger['total_usd']:.2f}")


COMMANDS = {"train": cmd_train, "score": cmd_score, "topics": cmd_topics, "spend": cmd_spend}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = Paths(args.data_dir or default_data_dir())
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
