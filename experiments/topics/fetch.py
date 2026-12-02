"""Topics step 1: download the archive (GET only) and write data/topics/archive.parquet.

    uv run python experiments/topics/fetch.py            # reuses cached pages when complete
    uv run python experiments/topics/fetch.py --refresh  # downloads again

One row per archived document, with the columns of `readwise_scorer.documents.COLUMNS` plus
`topics` (the document's topic tags, sorted) and `tags` (all its tags). Pages are cached under
data/topics/raw/, so an interrupted download resumes.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from readwise_scorer import documents as docs_mod
from readwise_scorer.readwise import ReadwiseClient

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "topics"
PREFIX = "topic-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--prefix", default=PREFIX)
    args = ap.parse_args()
    token = os.environ.get("READWISE_ACCESS_TOKEN")
    if not token:
        sys.exit("READWISE_ACCESS_TOKEN is not set")
    client = ReadwiseClient(token, cache_dir=DATA / "raw")
    found = client.list_documents({"location": "archive", "withHtmlContent": "true"}, "location_archive", args.refresh)
    found = [d for d in docs_mod.dedupe(found) if docs_mod.is_document(d)]
    df = docs_mod.to_frame(found)
    tags = [sorted(docs_mod.tag_names(d)) for d in found]
    df["tags"] = tags
    df["topics"] = [[t for t in ts if t.startswith(args.prefix)] for ts in tags]
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA / "archive.parquet")
    n_tagged = int((df["topics"].map(len) > 0).sum())
    n_topics = len({t for ts in df["topics"] for t in ts})
    print(f"{len(df)} archived documents, {n_tagged} with a {args.prefix}* tag, {n_topics} topics")


if __name__ == "__main__":
    main()
