"""Step 1: collect the data from Readwise Reader (GET only) and write the Parquet files
described in common.py.

    uv run python fetch.py            # uses cached API pages under data/raw/ when complete
    uv run python fetch.py --refresh  # re-downloads everything

Every list query is cached page by page as JSON under data/raw/<query>/. An interrupted
download resumes from the last cached page. The token is read from READWISE_ACCESS_TOKEN
and is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from langdetect import DetectorFactory, LangDetectException, detect

from common import DATA

API = "https://readwise.io/api/v3/list/"
RAW = DATA / "raw"
MIN_INTERVAL = 3.5  # seconds between requests (~17/min, under the ~20/min limit)
SCORE_TAGS = {"score-low": 0, "score-medium": 1, "score-high": 2}
NON_DOCS = {"highlight", "note"}

DetectorFactory.seed = 0
_last_request = 0.0


# ---------------------------------------------------------------- API + cache


def _get(params: dict) -> dict:
    global _last_request
    token = os.environ.get("READWISE_ACCESS_TOKEN")
    if not token:
        sys.exit("READWISE_ACCESS_TOKEN is not set")
    headers = {"Authorization": f"Token {token}"}
    for attempt in range(10):
        wait = MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            r = requests.get(API, params=params, headers=headers, timeout=120)
        except requests.RequestException as e:
            print(f"  network error ({type(e).__name__}), retrying", flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 429:
            retry = int(float(r.headers.get("Retry-After", "30"))) + 1
            print(f"  429, sleeping {retry}s", flush=True)
            time.sleep(retry)
            continue
        if r.status_code >= 500:
            print(f"  HTTP {r.status_code}, retrying", flush=True)
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"giving up on request {params}")


def fetch_all(name: str, params: dict, refresh: bool) -> list[dict]:
    """Paginate a list query, caching each page as data/raw/<name>/page_NNNN.json."""
    d = RAW / name
    if refresh and d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    cursor = None
    page = 0
    while True:
        f = d / f"page_{page:04d}.json"
        if f.exists():
            data = json.loads(f.read_text())
        else:
            q = dict(params)
            if cursor:
                q["pageCursor"] = cursor
            data = _get(q)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.rename(f)
            print(f"  {name}: page {page} ({len(data['results'])} items, count {data.get('count')})", flush=True)
        results.extend(data["results"])
        cursor = data.get("nextPageCursor")
        page += 1
        if not cursor:
            break
    return results


# ---------------------------------------------------------------- HTML -> text

BLOCKS = ["p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "div",
          "td", "th", "dt", "dd", "figcaption", "section", "article", "tr"]
_ws = re.compile(r"[ \t\r\f\v ]+")


def html_to_text(html: str | None) -> tuple[str, dict]:
    counts = dict(n_headings=0, n_lists=0, n_list_items=0, n_links=0, n_images=0, n_blockquotes=0)
    if not html:
        return "", counts
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style", "noscript", "template", "svg", "head"]):
        t.decompose()
    counts["n_headings"] = len(soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]))
    counts["n_lists"] = len(soup.find_all(["ul", "ol"]))
    counts["n_list_items"] = len(soup.find_all("li"))
    counts["n_links"] = len(soup.find_all("a", href=True))
    counts["n_images"] = len(soup.find_all("img"))
    counts["n_blockquotes"] = len(soup.find_all("blockquote"))

    for br in soup.find_all("br"):
        br.replace_with("\n")
    # Mark block boundaries, then split. Inner blocks are handled because every block
    # element gets a boundary marker on both sides.
    marker = " "
    for tag in soup.find_all(BLOCKS + ["ul", "ol", "table", "hr", "figure"]):
        tag.insert_before(marker)
        tag.insert_after(marker)
    raw = soup.get_text()
    paras = []
    for chunk in raw.split(marker):
        for line in chunk.split("\n"):
            line = _ws.sub(" ", line).strip()
            if line:
                paras.append(line)
    return "\n\n".join(paras), counts


def detect_lang(text: str) -> str:
    sample = text[:5000]
    if len(sample.split()) < 5:
        return "unknown"
    try:
        return detect(sample)
    except LangDetectException:
        return "unknown"


# ---------------------------------------------------------------- assembling rows

BASE_COLS = ["id", "url", "source_url", "title", "author", "site_name", "source", "category",
             "location", "word_count", "published_date", "saved_at", "reading_progress"]


def is_document(x: dict) -> bool:
    return not x.get("parent_id") and x.get("category") not in NON_DOCS


def to_frame(items: list[dict]) -> pd.DataFrame:
    rows = []
    for x in items:
        row = {c: x.get(c) for c in BASE_COLS}
        html = x.get("html_content") or ""
        text, counts = html_to_text(html)
        row["html"] = html
        row["text"] = text
        row["n_words"] = len(text.split())
        row.update(counts)
        row["short"] = row["n_words"] < 150
        row["lang"] = detect_lang(text)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["saved_at"] = pd.to_datetime(df["saved_at"], utc=True, errors="coerce", format="ISO8601")
    df["published_date"] = df["published_date"].astype("string")
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").astype("Int64")
    df["reading_progress"] = pd.to_numeric(df["reading_progress"], errors="coerce").astype(float)
    for c in ["n_words", "n_headings", "n_lists", "n_list_items", "n_links", "n_images", "n_blockquotes"]:
        df[c] = df[c].astype("int64")
    return df


def dedupe(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for x in items:
        if x["id"] not in seen:
            seen.add(x["id"])
            out.append(x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore cached API pages")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    # 1. Labelled items (tag filter and withHtmlContent work together in one request).
    print("Fetching labelled items")
    by_tag: dict[str, list[dict]] = {}
    for tag in SCORE_TAGS:
        by_tag[tag] = fetch_all(tag, {"tag": tag, "withHtmlContent": "true"}, args.refresh)
    labelled = dedupe([x for t in SCORE_TAGS for x in by_tag[t]])
    n_raw = len(labelled)
    labelled = [x for x in labelled if is_document(x)]
    print(f"  {n_raw} tagged items, {len(labelled)} real documents")

    conflicts = [x for x in labelled if len(set(x.get("tags") or {}) & set(SCORE_TAGS)) > 1]
    for x in conflicts:
        print(f"  dropping conflicting-label item {x['id']}: {sorted(set(x['tags']) & set(SCORE_TAGS))} ({x.get('title')!r})")
    conflict_ids = {x["id"] for x in conflicts}
    labelled = [x for x in labelled if x["id"] not in conflict_ids]

    # 2. Highlights -> parent ids.
    print("Fetching highlights")
    highlights = fetch_all("highlights", {"category": "highlight"}, args.refresh)
    highlighted = {h["parent_id"] for h in highlights if h.get("parent_id")}
    print(f"  {len(highlights)} highlights on {len(highlighted)} documents")

    # 3. Unlabelled populations.
    print("Fetching Later")
    later = [x for x in dedupe(fetch_all("later", {"location": "later", "withHtmlContent": "true"}, args.refresh))
             if is_document(x)]
    print("Fetching archive (long: ~115 requests)")
    archive = fetch_all("archive", {"location": "archive", "withHtmlContent": "true"}, args.refresh)
    archive_unread = [x for x in dedupe(archive)
                      if is_document(x) and (x.get("reading_progress") or 0) == 0
                      and not (set(x.get("tags") or {}) & set(SCORE_TAGS))]

    # 4. Build frames.
    print("Extracting text")
    items = to_frame(labelled)
    meta = {x["id"]: x for x in labelled}
    items["label"] = [next(SCORE_TAGS[t] for t in meta[i]["tags"] if t in SCORE_TAGS) for i in items["id"]]
    items["label"] = items["label"].astype("int64")
    # label_at: the score tag's `created` timestamp would be the natural choice, but on
    # 2026-11-29 ~96% of score tags were rewritten (created 09:45-10:24 UTC that day), so it
    # no longer reflects when the item was scored. Use last_moved_at (the move to the archive
    # after reading, which is when items were scored), falling back to last_opened_at, saved_at.
    tag_created = pd.to_datetime(
        [meta[i]["tags"][next(t for t in meta[i]["tags"] if t in SCORE_TAGS)]["created"] for i in items["id"]],
        unit="ms", utc=True)
    n_rewritten = int((tag_created >= pd.Timestamp("2026-11-29", tz="UTC")).sum())
    print(f"  {n_rewritten}/{len(items)} score tags carry a 2026-11-29 created timestamp; using last_moved_at as label_at")
    def _ts(i):
        x = meta[i]
        return x.get("last_moved_at") or x.get("last_opened_at") or x.get("saved_at")
    items["label_at"] = pd.to_datetime([_ts(i) for i in items["id"]], utc=True, format="ISO8601")
    items["has_highlight"] = items["id"].isin(highlighted)
    items["is_favorite"] = ["favorite" in (meta[i].get("tags") or {}) for i in items["id"]]
    items = items.reset_index(drop=True)
    items.to_parquet(DATA / "items.parquet", index=False)

    later_df = to_frame(later)
    later_df.to_parquet(DATA / "later.parquet", index=False)
    arch_df = to_frame(archive_unread)
    arch_df.to_parquet(DATA / "archive_unread.parquet", index=False)

    summary(items, later_df, arch_df, len(archive))


def summary(items: pd.DataFrame, later: pd.DataFrame, arch: pd.DataFrame, n_archive_raw: int) -> None:
    pd.set_option("display.width", 160)
    names = {0: "low", 1: "medium", 2: "high"}
    print("\n=== Summary ===")
    print(f"Labelled items: {len(items)}")
    print("Per label:", {names[k]: int(v) for k, v in items["label"].value_counts().sort_index().items()})
    g = items.groupby("category")
    tab = pd.DataFrame({
        "n": g.size(),
        "short": g["short"].sum(),
        "empty_text": g["n_words"].apply(lambda s: int((s == 0).sum())),
        "median_n_words": g["n_words"].median(),
        "median_rw_words": g["word_count"].median(),
        "median_ratio": g.apply(lambda d: (d["n_words"] / d["word_count"].where(d["word_count"] > 0)).median()),
    })
    print("\nPer category:\n", tab.round(2).to_string())
    print(f"\nShort items (<150 words): {int(items['short'].sum())}")
    print("Languages:", items["lang"].value_counts().to_dict())
    print("\nhas_highlight rate by label:",
          {names[k]: round(float(v), 3) for k, v in items.groupby("label")["has_highlight"].mean().items()})
    print("is_favorite rate by label:",
          {names[k]: round(float(v), 3) for k, v in items.groupby("label")["is_favorite"].mean().items()})
    print(f"label_at range: {items['label_at'].min()} .. {items['label_at'].max()}"
          f" ({items['label_at'].dt.date.nunique()} distinct days)")
    print(f"\nLater: {len(later)} docs, short {int(later['short'].sum())}, langs {later['lang'].value_counts().head(5).to_dict()}")
    print(f"Archive: {n_archive_raw} raw items -> archive_unread {len(arch)} docs, short {int(arch['short'].sum())}")


if __name__ == "__main__":
    main()
