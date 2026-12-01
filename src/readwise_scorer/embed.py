"""Content embeddings (feature block B): bge-m3, run locally.

Each document's text is split into chunks of at most 400 model tokens: paragraphs are packed
greedily, an overlong paragraph is split into sentences, and an overlong sentence into token
windows. The first 24 chunks are embedded (title prepended to the first one), each chunk
vector is L2-normalised, and the document vector is their normalised mean (1,024 numbers).

Embeddings are cached by document id in a Parquet file per model, so each document is only
embedded once.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MIN_WORDS = 30  # below this, embed the title plus whatever text there is

_SENTENCE = re.compile(r"(?<=[.!?…])[\"'”’»)\]]*\s+(?=\S)")
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class EmbedSpec:
    model_id: str = "BAAI/bge-m3"
    max_tokens: int = 400  # chunk size in model tokens, special tokens excluded
    max_chunks: int = 24  # chunks embedded per document (the first ones)
    batch_size: int = 32

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9]+", "-", self.model_id).strip("-").lower()


DEFAULT_SPEC = EmbedSpec()


# ---------------------------------------------------------------------- chunking


def _spans(text: str, pattern: re.Pattern, start: int, end: int) -> list[tuple[int, int]]:
    spans, pos = [], start
    for m in pattern.finditer(text, start, end):
        if text[pos : m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if text[pos:end].strip():
        spans.append((pos, end))
    return spans


def chunk_text(text: str, tokenizer, max_tokens: int) -> list[str]:
    """Pack paragraphs (then sentences, then token windows) into chunks of <= max_tokens tokens.

    `tokenizer` is a Hugging Face fast tokenizer (it must return `offset_mapping`).
    """
    if not text.strip():
        return []
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    if len(offsets) == 0:
        return []
    starts = offsets[:, 0]

    def n_tokens(a: int, b: int) -> int:
        return int(np.searchsorted(starts, b, "left") - np.searchsorted(starts, a, "left"))

    units: list[tuple[int, int, int]] = []  # (start, end, n_tokens)
    for a, b in _spans(text, _PARAGRAPH, 0, len(text)):
        n = n_tokens(a, b)
        if n <= max_tokens:
            units.append((a, b, n))
            continue
        for sa, sb in _spans(text, _SENTENCE, a, b):
            sn = n_tokens(sa, sb)
            if sn <= max_tokens:
                units.append((sa, sb, sn))
                continue
            i0 = int(np.searchsorted(starts, sa, "left"))
            i1 = int(np.searchsorted(starts, sb, "left"))
            for w in range(i0, i1, max_tokens):
                we = min(w + max_tokens, i1)
                ca = int(offsets[w, 0])
                cb = int(offsets[we - 1, 1]) if we < i1 else sb
                if text[ca:cb].strip():
                    units.append((ca, cb, we - w))

    chunks: list[str] = []
    cur_a: int | None = None
    cur_b = cur_n = 0
    for a, b, n in units:
        if cur_a is not None and cur_n + n > max_tokens:
            chunks.append(text[cur_a:cur_b].strip())
            cur_a = None
        if cur_a is None:
            cur_a, cur_n = a, 0
        cur_b, cur_n = b, cur_n + n
    if cur_a is not None:
        chunks.append(text[cur_a:cur_b].strip())
    return [c for c in chunks if c]


def document_chunks(title: str, text: str, n_words: int, site_name: str, tokenizer, spec: EmbedSpec) -> list[str]:
    """The chunks embedded for one document."""
    title = (title or "").strip()
    thin = n_words < MIN_WORDS
    if thin:
        text = "\n\n".join(t for t in [title, (text or "").strip()] if t)
    chunks = chunk_text(text or "", tokenizer, spec.max_tokens)
    if not chunks:
        chunks = [title or site_name or "untitled"]
    chunks = chunks[: spec.max_chunks]
    if title and not thin:
        chunks[0] = f"{title}\n\n{chunks[0]}"
    return chunks


# ---------------------------------------------------------------------- model


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder:
    """Lazily loads the model on first use (about 2 GB, downloaded from Hugging Face once)."""

    def __init__(self, spec: EmbedSpec = DEFAULT_SPEC, log: Callable[[str], None] = print):
        self.spec = spec
        self._log = log
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = _device()
            self._log(f"Loading {self.spec.model_id} on {device}")
            model = SentenceTransformer(self.spec.model_id, device=device)
            # room for the title and special tokens; bounds the padding cost
            model.max_seq_length = min(model.max_seq_length, self.spec.max_tokens + 96)
            if device in ("mps", "cuda"):
                model.half()  # about 3x faster; cosine to fp32 above 0.9996
            self._model = model
        return self._model

    def embed(self, df: pd.DataFrame, group: int = 400) -> pd.DataFrame:
        """Columns id, e0..e{dim-1} for each row of df (needs id, title, text, n_words, site_name)."""
        model = self._load()
        dim = model.get_embedding_dimension()
        ids, vectors = [], []
        rows = list(df[["id", "title", "text", "n_words", "site_name"]].itertuples(index=False))
        t0 = time.monotonic()
        for g in range(0, len(rows), group):
            batch = rows[g : g + group]
            chunks, owner = [], []
            for i, row in enumerate(batch):
                c = document_chunks(row.title, row.text, int(row.n_words), row.site_name, model.tokenizer, self.spec)
                chunks += c
                owner += [i] * len(c)
            emb = model.encode(
                chunks,
                batch_size=self.spec.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            owner_idx = np.asarray(owner)
            sums = np.zeros((len(batch), dim), dtype=np.float64)
            np.add.at(sums, owner_idx, emb.astype(np.float64))
            sums /= np.bincount(owner_idx, minlength=len(batch))[:, None]
            sums /= np.linalg.norm(sums, axis=1, keepdims=True)
            ids += [str(r.id) for r in batch]
            vectors.append(sums.astype(np.float32))
            done = g + len(batch)
            self._log(f"  embedded {done}/{len(rows)} documents ({time.monotonic() - t0:.0f}s)")
        matrix = np.vstack(vectors) if vectors else np.zeros((0, dim), np.float32)
        out = pd.DataFrame(matrix, columns=[f"e{i}" for i in range(dim)])
        out.insert(0, "id", ids)
        return out


class EmbeddingCache:
    """Embeddings by document id, stored in `<directory>/<model-slug>.parquet`."""

    def __init__(self, directory: Path, embedder: Embedder):
        self.path = directory / f"{embedder.spec.slug}.parquet"
        self.embedder = embedder

    def _load(self) -> pd.DataFrame | None:
        if not self.path.exists():
            return None
        df = pd.read_parquet(self.path)
        df["id"] = df["id"].astype(str)
        return df

    def get(self, df: pd.DataFrame) -> pd.DataFrame:
        """Embeddings for every id in df, computing and storing only the missing ones."""
        if df.empty:
            return pd.DataFrame(columns=["id"])
        cached = self._load()
        known = set(cached["id"]) if cached is not None else set()
        todo = df[~df["id"].astype(str).isin(known)].drop_duplicates("id")
        if len(todo):
            self.embedder._log(f"Embedding {len(todo)} new documents with {self.embedder.spec.model_id}")
            new = self.embedder.embed(todo)
            cached = new if cached is None else pd.concat([cached, new], ignore_index=True)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            cached.to_parquet(tmp, index=False)
            tmp.rename(self.path)
        wanted = df["id"].astype(str).drop_duplicates()
        return cached.set_index("id").loc[wanted].reset_index()
