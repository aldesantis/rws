"""Turn Reader API documents into rows of plain text and metadata."""

from __future__ import annotations

import re

import pandas as pd
from bs4 import BeautifulSoup

# Reader returns highlights and notes from the same endpoint as documents.
NON_DOCUMENT_CATEGORIES = frozenset({"highlight", "note"})

COLUMNS = [
    "id",
    "url",
    "title",
    "author",
    "site_name",
    "category",
    "location",
    "word_count",
    "saved_at",
    "text",
    "n_words",
]

_BLOCKS = [
    "p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "div",
    "td", "th", "dt", "dd", "figcaption", "section", "article", "tr",
    "ul", "ol", "table", "hr", "figure",
]  # fmt: skip
_WHITESPACE = re.compile(r"[ \t\r\f\v ]+")
_MARKER = " "  # paragraph separator, used to mark block boundaries


def html_to_text(html: str | None) -> str:
    """Plain text with one blank line between blocks (paragraphs, list items, headings...)."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "template", "svg", "head"]):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(_BLOCKS):
        tag.insert_before(_MARKER)
        tag.insert_after(_MARKER)
    paragraphs = []
    for chunk in soup.get_text().split(_MARKER):
        for line in chunk.split("\n"):
            line = _WHITESPACE.sub(" ", line).strip()
            if line:
                paragraphs.append(line)
    return "\n\n".join(paragraphs)


def is_document(doc: dict) -> bool:
    """True for saved documents; False for highlights, notes and other child items."""
    return not doc.get("parent_id") and doc.get("category") not in NON_DOCUMENT_CATEGORIES


def tag_names(doc: dict) -> list[str]:
    """A document's tag names. Reader keys tags by a slug and stores the name inside."""
    return [(v or {}).get("name") or k for k, v in (doc.get("tags") or {}).items()]


def dedupe(docs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for doc in docs:
        if doc["id"] not in seen:
            seen.add(doc["id"])
            out.append(doc)
    return out


def to_frame(docs: list[dict]) -> pd.DataFrame:
    """One row per document, with the columns in COLUMNS. Needs `html_content` for the text."""
    rows = []
    for doc in docs:
        text = html_to_text(doc.get("html_content"))
        rows.append(
            {
                "id": str(doc["id"]),
                "url": doc.get("source_url") or doc.get("url"),
                "title": doc.get("title") or "",
                "author": doc.get("author") or "",
                "site_name": doc.get("site_name") or "",
                "category": doc.get("category") or "",
                "location": doc.get("location") or "",
                "word_count": doc.get("word_count"),
                "saved_at": doc.get("saved_at"),
                "text": text,
                "n_words": len(text.split()),
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").astype("Int64")
    df["n_words"] = df["n_words"].astype("int64")
    return df


def length(df: pd.DataFrame) -> pd.Series:
    """Reader's word count, falling back to the extracted text's word count."""
    wc = pd.to_numeric(df["word_count"], errors="coerce")
    return wc.fillna(pd.to_numeric(df["n_words"], errors="coerce")).astype(float)
