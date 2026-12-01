"""Shared paths, data loading and the fixed splits every step uses.

Contract (written by fetch.py):
  data/items.parquet      labelled documents, one row each (conflicting-label item dropped)
  data/archive_unread.parquet  archived, reading_progress == 0, no score tag (selection-bias check)
  data/later.parquet      Later queue items (step 7)
All three share the columns below except label / label_at / has_highlight / is_favorite.

Columns:
  id, url, source_url, title, author, site_name, source, category, location,
  word_count (Readwise), published_date, saved_at, reading_progress,
  html, text (plain text, paragraphs separated by "\\n\\n"), n_words (of text),
  n_headings, n_lists, n_list_items, n_links, n_images, n_blockquotes,
  short (n_words < 150), lang ("en", "it", or other ISO code),
  label (0 low, 1 medium, 2 high), label_at (UTC datetime the score tag was created),
  has_highlight (bool, validation only), is_favorite (bool, validation only)

Feature files (written by features.py), all keyed by `id`, covering every id in all three data files:
  features/A_meta.parquet       raw metadata columns for set A (tokenised inside CV by evaluate.py)
  features/B_content.parquet    bge-m3 mean-pooled chunk embeddings, columns e0..eN
  features/C_styledistance.parquet, features/C_wegmann.parquet   style embeddings, columns e0..eN
  features/D_stats.parquet      hand-built style statistics, named columns
LLM outputs (written by llm_judge.py): features/E_llm_<variant>.parquet keyed by id.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FEATURES = ROOT / "features"
SEED = 20261129


def load_items() -> pd.DataFrame:
    return pd.read_parquet(DATA / "items.parquet")


def time_split(df: pd.DataFrame, frac: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, test): oldest `frac` of labels by label_at vs newest rest.
    Ties broken by id so the split is deterministic. Used by step 3 eval 2 and the whole LLM arm."""
    order = df.sort_values(["label_at", "id"]).index
    n_train = int(round(len(df) * frac))
    train_idx = set(order[:n_train])
    train = df.index.isin(train_idx)
    return train, ~train


def source_key(df: pd.DataFrame) -> pd.Series:
    """Group key for leave-source-out: site_name, falling back to URL host."""
    host = df["source_url"].fillna(df["url"]).fillna("").str.extract(r"https?://(?:www\.)?([^/]+)")[0]
    key = df["site_name"].fillna("").str.strip().str.lower()
    return key.where(key != "", host.fillna("unknown"))
