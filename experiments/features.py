"""Step 2: build feature sets A (metadata), B (content embedding), C (style embeddings), D (style stats).

Every set is keyed by `id` and written to features/<name>.parquet (see common.py for the contract).

Usage:
  uv run python features.py                      # build every missing set (incremental)
  uv run python features.py --sets B C_wegmann   # only some sets
  uv run python features.py --force              # rebuild from scratch
  uv run python features.py --archive-sample 2000  # B/C only embed a seeded sample of archive_unread
  uv run python features.py --check              # sanity checks + quick AUCs on labelled items
  uv run python features.py --synthetic DIR      # run on a synthetic toy dataset written to DIR

Incremental: if a parquet already exists, only ids missing from it are computed and appended,
unless --force is given.

Chunking (B, C): paragraphs ("\\n\\n") are packed greedily into chunks of at most `max_tokens`
model tokens; a paragraph that is too long is split into sentences, and a sentence that is too
long is split into token windows. B prepends the title to the first chunk; C does not.
Documents with fewer than MIN_WORDS words of text are embedded from title (+ whatever text) instead.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import common
from common import SEED

MIN_WORDS = 30  # below this, text is too thin to embed alone / to compute ratio stats on

# --------------------------------------------------------------------------------------------
# Data loading


def load_all(data_dir: Path) -> pd.DataFrame:
    """Union of labelled, later and archive_unread, one row per id (labelled wins on duplicates)."""
    frames = []
    for name in ["items", "later", "archive_unread"]:
        path = data_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path)
        df["_split"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("id", keep="first").reset_index(drop=True)
    for col in ["text", "title", "author", "site_name", "category", "source", "lang"]:
        if col in df:
            df[col] = df[col].fillna("").astype(str)
    df["short"] = df["short"].fillna(df["n_words"].fillna(0) < 150).astype(bool)
    df["n_words"] = pd.to_numeric(df["n_words"], errors="coerce").fillna(0).astype(int)
    return df


def archive_sample_ids(df: pd.DataFrame, n: int | None) -> set:
    """Ids to embed: everything except archive_unread, plus a seeded sample of n archive items."""
    arch = df.loc[df["_split"] == "archive_unread", "id"].sort_values().to_numpy()
    keep = set(df.loc[df["_split"] != "archive_unread", "id"])
    if n is None or n >= len(arch):
        return keep | set(arch)
    rng = np.random.default_rng(SEED)
    return keep | set(rng.choice(arch, size=n, replace=False))


# --------------------------------------------------------------------------------------------
# A. metadata

BANDS = [(-np.inf, 300, "<300"), (300, 800, "300-800"), (800, 1500, "800-1500"),
         (1500, 3000, "1500-3000"), (3000, 6000, "3000-6000"), (6000, np.inf, ">6000")]


def word_band(wc: float) -> str:
    if wc is None or pd.isna(wc):
        return "unknown"
    for lo, hi, name in BANDS:
        if lo <= wc < hi:
            return name
    return "unknown"


def build_A(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["id", "site_name", "author", "category", "source"]].copy()
    for c in ["site_name", "author", "category", "source"]:
        out[c] = out[c].str.strip().replace("", None)  # missing stays missing
    out["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").astype("float64")
    out["word_band"] = out["word_count"].map(word_band)
    return out


# --------------------------------------------------------------------------------------------
# Chunking

SENT_RE = re.compile(r"(?<=[.!?…])[\"'”’»)\]]*\s+(?=\S)")
PARA_RE = re.compile(r"\n\s*\n")


def _spans(text: str, pattern: re.Pattern, start: int, end: int) -> list[tuple[int, int]]:
    """Split text[start:end] on pattern, returning non-empty (a, b) char spans in text coords."""
    spans, pos = [], start
    for m in pattern.finditer(text, start, end):
        if text[pos:m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if text[pos:end].strip():
        spans.append((pos, end))
    return spans


def chunk_text(text: str, tokenizer, max_tokens: int) -> list[str]:
    """Pack paragraphs (then sentences, then token windows) into chunks of <= max_tokens tokens."""
    if not text.strip():
        return []
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offs = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    if len(offs) == 0:
        return []
    tstarts = offs[:, 0]

    def ntok(a: int, b: int) -> int:
        return int(np.searchsorted(tstarts, b, "left") - np.searchsorted(tstarts, a, "left"))

    units: list[tuple[int, int, int]] = []  # (a, b, n_tokens)
    for a, b in _spans(text, PARA_RE, 0, len(text)):
        n = ntok(a, b)
        if n <= max_tokens:
            units.append((a, b, n))
            continue
        for sa, sb in _spans(text, SENT_RE, a, b):
            sn = ntok(sa, sb)
            if sn <= max_tokens:
                units.append((sa, sb, sn))
                continue
            i0 = int(np.searchsorted(tstarts, sa, "left"))
            i1 = int(np.searchsorted(tstarts, sb, "left"))
            for w in range(i0, i1, max_tokens):
                we = min(w + max_tokens, i1)
                ca = int(offs[w, 0])
                cb = int(offs[we - 1, 1]) if we < i1 else sb
                if text[ca:cb].strip():
                    units.append((ca, cb, we - w))

    chunks, cur_a, cur_b, cur_n = [], None, None, 0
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


def select_chunks(chunks: list[str], cap: int, mode: str) -> list[str]:
    if len(chunks) <= cap:
        return chunks
    if mode == "first":
        return chunks[:cap]
    idx = np.unique(np.linspace(0, len(chunks) - 1, cap).round().astype(int))  # evenly spaced
    return [chunks[i] for i in idx]


# --------------------------------------------------------------------------------------------
# B / C. embeddings


@dataclass
class EmbedSpec:
    name: str
    model_id: str
    max_tokens: int  # chunk size in model tokens (special tokens excluded)
    cap: int  # max chunks embedded per document
    select: str  # "first" or "spread"
    prepend_title: bool
    batch_size: int


SPECS = {
    "B_content": EmbedSpec("B_content", "BAAI/bge-m3", 400, 24, "first", True, 32),
    "C_styledistance": EmbedSpec("C_styledistance", "StyleDistance/styledistance", 128, 32, "spread", False, 128),
    "C_wegmann": EmbedSpec("C_wegmann", "AnnaWegmann/Style-Embedding", 128, 32, "spread", False, 128),
}


def doc_chunks(row, spec: EmbedSpec, tokenizer) -> tuple[list[str], int]:
    text, title = row.text, row.title.strip()
    thin = row.n_words < MIN_WORDS
    if thin:
        # embed the title (plus whatever little text exists) instead
        text = "\n\n".join(t for t in [title, text.strip()] if t)
    chunks = chunk_text(text, tokenizer, spec.max_tokens)
    if not chunks:
        chunks = [title or row.site_name or "untitled"]
    n_total = len(chunks)
    chunks = select_chunks(chunks, spec.cap, spec.select)
    if spec.prepend_title and title and not thin:
        chunks[0] = f"{title}\n\n{chunks[0]}"
    return chunks, n_total


def build_embeddings(df: pd.DataFrame, spec: EmbedSpec, group: int = 400) -> pd.DataFrame:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(spec.model_id, device=device)
    # room for the title on B and for special tokens; bounds padding cost
    model.max_seq_length = min(model.max_seq_length, spec.max_tokens + (96 if spec.prepend_title else 8))
    if spec.model_id == "BAAI/bge-m3" and device == "mps":
        model.half()  # ~3x faster on MPS; cosine to fp32 embeddings > 0.9996 in testing
    tok = model.tokenizer
    dim = model.get_sentence_embedding_dimension()

    out_ids, out_vecs, out_n = [], [], []
    t0 = time.time()
    rows = list(df.itertuples(index=False))
    for g in range(0, len(rows), group):
        batch = rows[g:g + group]
        all_chunks, owner, n_total = [], [], []
        for i, row in enumerate(batch):
            chunks, n = doc_chunks(row, spec, tok)
            all_chunks += chunks
            owner += [i] * len(chunks)
            n_total.append(n)
        emb = model.encode(all_chunks, batch_size=spec.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
        owner = np.asarray(owner)
        sums = np.zeros((len(batch), dim), dtype=np.float64)
        np.add.at(sums, owner, emb.astype(np.float64))
        sums /= np.bincount(owner, minlength=len(batch))[:, None]
        sums /= np.linalg.norm(sums, axis=1, keepdims=True)
        out_ids += [r.id for r in batch]
        out_vecs.append(sums.astype(np.float32))
        out_n += n_total
        done = g + len(batch)
        el = time.time() - t0
        print(f"  {spec.name}: {done}/{len(rows)} docs, {len(all_chunks)} chunks in group, "
              f"{el:.0f}s elapsed, ETA {el / done * (len(rows) - done):.0f}s", flush=True)
    vecs = np.vstack(out_vecs) if out_vecs else np.zeros((0, dim), np.float32)
    out = pd.DataFrame(vecs, columns=[f"e{i}" for i in range(dim)])
    out.insert(0, "id", out_ids)
    out["n_chunks"] = np.asarray(out_n, dtype=np.int32)
    return out


# --------------------------------------------------------------------------------------------
# D. style statistics

WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
QUOTE_RE = re.compile(r"[\"“”«»„]")

PRON1 = {
    "en": {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves", "i'm", "i've",
           "i'd", "i'll", "we're", "we've", "we'd", "we'll"},
    "it": {"io", "me", "mi", "mio", "mia", "miei", "mie", "noi", "ci", "nostro", "nostra", "nostri",
           "nostre", "sono"},  # "sono" is 1st sing. or 3rd pl.; dropped below
}
PRON1["it"].discard("sono")
PRON2 = {
    "en": {"you", "your", "yours", "yourself", "yourselves", "you're", "you've", "you'd", "you'll"},
    "it": {"tu", "te", "ti", "tuo", "tua", "tuoi", "tue", "voi", "vi", "vostro", "vostra", "vostri", "vostre"},
}
HEDGE = {
    "en": {"maybe", "perhaps", "possibly", "probably", "likely", "unlikely", "might", "may", "could",
           "seem", "seems", "seemed", "appear", "appears", "apparently", "arguably", "somewhat",
           "roughly", "approximately", "presumably", "generally", "often", "sometimes", "tend",
           "tends", "suggest", "suggests", "unclear", "uncertain", "guess", "suppose", "possible"},
    "it": {"forse", "probabilmente", "possibilmente", "magari", "sembra", "sembrano", "sembrava",
           "pare", "potrebbe", "potrebbero", "circa", "piuttosto", "presumibilmente", "apparentemente",
           "generalmente", "spesso", "talvolta", "probabile", "possibile", "incerto", "ipotesi",
           "suppongo", "credo"},
}
HEDGE_BIGRAMS = {"en": {("sort", "of"), ("kind", "of"), ("i", "think"), ("i", "believe")},
                 "it": {("più", "o"), ("in", "qualche"), ("un", "po'")}}

HTML_COUNTS = ["n_headings", "n_lists", "n_list_items", "n_links", "n_images", "n_blockquotes"]

D_COLUMNS = [
    "sent_len_mean", "sent_len_sd", "para_len_mean", "para_len_sd", "n_paragraphs_log",
    "mattr50", "ttr1000", "word_len_mean", "long_word_share", "syllables_per_word",
    "pron1_rate", "pron2_rate", "question_rate", "exclamation_rate", "number_rate", "quote_rate",
    "hedge_rate", "headings_pk", "lists_pk", "list_items_pk", "links_pk", "images_pk",
    "blockquotes_pk", "long_sentence_share", "readability_raw", "readability", "log10_n_words",
]


def mattr(words: list[str], window: int = 50) -> float:
    if len(words) < window:
        return len(set(words)) / len(words) if words else np.nan
    from collections import Counter
    c = Counter(words[:window])
    total = len(c)
    acc = total
    for i in range(window, len(words)):
        out, inn = words[i - window], words[i]
        c[out] -= 1
        if c[out] == 0:
            del c[out]
        c[inn] += 1
        acc += len(c)
    return acc / (window * (len(words) - window + 1))


def text_stats(text: str, lang: str) -> dict:
    import textstat

    L = "it" if lang == "it" else "en"
    paras = [p for p in PARA_RE.split(text) if p.strip()]
    sents = [s for p in paras for s in SENT_RE.split(p) if WORD_RE.search(s)]
    matches = list(WORD_RE.finditer(text))
    words = [m.group().lower().replace("’", "'") for m in matches]
    nw = len(words)
    r = {c: np.nan for c in D_COLUMNS}
    r["log10_n_words"] = math.log10(nw + 1)
    r["n_paragraphs_log"] = math.log10(len(paras) + 1)
    if nw < MIN_WORDS:
        return r
    pk = 1000.0 / nw
    slen = np.array([len(WORD_RE.findall(s)) for s in sents]) if sents else np.array([nw])
    plen = np.array([len(WORD_RE.findall(p)) for p in paras])
    plen = plen[plen > 0]
    r["sent_len_mean"], r["sent_len_sd"] = slen.mean(), slen.std()
    r["para_len_mean"], r["para_len_sd"] = plen.mean(), plen.std()
    r["long_sentence_share"] = float((slen > 30).mean())
    r["mattr50"] = mattr(words[:2000])
    r["ttr1000"] = len(set(words[:1000])) / min(nw, 1000)
    wl = np.array([len(w) for w in words])
    r["word_len_mean"] = wl.mean()
    r["long_word_share"] = float((wl > 6).mean())
    r["pron1_rate"] = sum(w in PRON1[L] for w in words) * pk
    r["pron2_rate"] = sum(w in PRON2[L] for w in words) * pk
    hedges = sum(w in HEDGE[L] for w in words)
    hedges += sum((a, b) in HEDGE_BIGRAMS[L] for a, b in zip(words, words[1:]))
    r["hedge_rate"] = hedges * pk
    ns = max(len(sents), 1)
    r["question_rate"] = sum(s.rstrip().rstrip("\"'”’»)").endswith("?") for s in sents) / ns
    r["exclamation_rate"] = sum(s.rstrip().rstrip("\"'”’»)").endswith("!") for s in sents) / ns
    r["number_rate"] = len(NUM_RE.findall(text)) * pk
    r["quote_rate"] = len(QUOTE_RE.findall(text)) / 2 * pk
    # readability on the first ~3000 words (textstat is slow on very long texts)
    sample = text if nw <= 3000 else text[: matches[3000].start()]
    textstat.set_lang(L)
    try:
        r["syllables_per_word"] = textstat.syllable_count(sample) / max(len(WORD_RE.findall(sample)), 1)
        r["readability_raw"] = textstat.gulpease_index(sample) if L == "it" else textstat.flesch_reading_ease(sample)
    except Exception:
        pass
    return r


def build_D(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    t0 = time.time()
    for i, row in enumerate(df.itertuples(index=False)):
        rows.append(text_stats(row.text, row.lang))
        if (i + 1) % 1000 == 0:
            print(f"  D_stats: {i + 1}/{len(df)} docs, {time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows, columns=D_COLUMNS)
    nw = df["n_words"].to_numpy().astype(float)
    ok = nw >= MIN_WORDS
    for c, name in zip(HTML_COUNTS, ["headings_pk", "lists_pk", "list_items_pk", "links_pk", "images_pk", "blockquotes_pk"]):
        v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy() * 1000.0 / np.maximum(nw, 1)
        out[name] = np.where(ok, v, np.nan)
    # unpunctuated text (lists, code, transcripts) gives absurd Flesch values like -3000; clip to a sane range
    out["readability_raw"] = out["readability_raw"].clip(-50, 120)
    # readability normalised per language group (Flesch and Gulpease are on different scales)
    grp = np.where(df["lang"].to_numpy() == "it", "it", "en")
    out["readability"] = np.nan
    for g in np.unique(grp):
        m = (grp == g) & ok & out["readability_raw"].notna().to_numpy()
        if m.sum() >= 2:
            mu, sd = out.loc[m, "readability_raw"].mean(), out.loc[m, "readability_raw"].std() or 1.0
            sel = grp == g
            out.loc[sel, "readability"] = (out.loc[sel, "readability_raw"] - mu) / sd
    # fill NaNs with medians over non-short docs, keep the short flag
    ref = out[~df["short"].to_numpy().astype(bool)] if (~df["short"].astype(bool)).any() else out
    med = ref.median(numeric_only=True).fillna(0.0)
    out = out.fillna(med).fillna(0.0)
    out.insert(0, "id", df["id"].to_numpy())
    out["short"] = df["short"].astype(bool).to_numpy()
    return out


# --------------------------------------------------------------------------------------------
# Driver


def run(df: pd.DataFrame, feat_dir: Path, sets: list[str], force: bool, embed_ids: set | None) -> None:
    feat_dir.mkdir(parents=True, exist_ok=True)
    for name in sets:
        path = feat_dir / f"{name}.parquet"
        target = df if (embed_ids is None or name in ("A_meta", "D_stats")) else df[df["id"].isin(embed_ids)]
        existing = None
        if path.exists() and not force:
            existing = pd.read_parquet(path)
            todo = target[~target["id"].isin(set(existing["id"]))]
            if todo.empty:
                print(f"{name}: up to date ({len(existing)} rows), skipping")
                continue
            if name == "D_stats":  # per-language normalisation and median fill are global: rebuild
                todo, existing = target, None
        else:
            todo = target
        print(f"{name}: computing {len(todo)} docs", flush=True)
        t0 = time.time()
        if name == "A_meta":
            out = build_A(todo)
        elif name == "D_stats":
            out = build_D(todo)
        else:
            out = build_embeddings(todo, SPECS[name])
        if existing is not None:
            out = pd.concat([existing, out], ignore_index=True)
        out.to_parquet(path, index=False)
        print(f"{name}: wrote {len(out)} rows to {path} in {time.time() - t0:.0f}s", flush=True)


def check(df: pd.DataFrame, feat_dir: Path, sets: list[str], embed_ids: set | None) -> None:
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    lab = df[df["_split"] == "items"][["id", "label"]]
    y_all = (lab["label"] == 2).astype(int)
    for name in sets:
        f = pd.read_parquet(feat_dir / f"{name}.parquet")
        expected = len(df) if (embed_ids is None or name in ("A_meta", "D_stats")) else len(embed_ids)
        dup = f["id"].duplicated().sum()
        msg = f"{name}: rows={len(f)} expected={expected} dup_ids={dup}"
        num = f.select_dtypes("number")
        msg += f" NaNs={int(num.isna().sum().sum())}"
        ecols = [c for c in f.columns if re.fullmatch(r"e\d+", c)]
        if ecols:
            norms = np.linalg.norm(f[ecols].to_numpy(), axis=1)
            msg += f" dim={len(ecols)} norm[min,max]=[{norms.min():.4f},{norms.max():.4f}]"
            msg += f" n_chunks median={f['n_chunks'].median():.0f} max={f['n_chunks'].max()}"
        m = lab.merge(f, on="id", how="inner")
        y = (m["label"] == 2).astype(int).to_numpy()
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        if name == "A_meta":
            X = m[["site_name", "author", "category", "source", "word_band"]].fillna("")
            pipe = make_pipeline(OneHotEncoder(handle_unknown="ignore", min_frequency=3),
                                 LogisticRegression(C=1, class_weight="balanced", max_iter=2000))
        elif ecols:
            X = m[ecols].to_numpy()
            pipe = make_pipeline(PCA(min(64, int(len(y) * 0.8) - 1), random_state=SEED), StandardScaler(),
                                 LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
        else:
            X = m[[c for c in f.columns if c not in ("id",)]].astype(float).to_numpy()
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2000))
        if len(np.unique(y)) == 2 and min(np.bincount(y)) >= 5:
            auc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
            msg += f" | AUC high-vs-rest {auc.mean():.3f} ± {auc.std():.3f} (n={len(y)})"
        print(msg)


def make_synthetic(out: Path) -> None:
    """Small contract-shaped dataset: English and Italian paragraphs, plus a tweet stub and an empty doc."""
    rng = np.random.default_rng(SEED)
    en = ["The argument here is simple. Most teams don't fail for lack of ideas; they fail because "
          "they can't tell which ideas matter. I think that's the whole game.",
          "Shares of the retailer rose 4.2% on Tuesday after quarterly revenue beat estimates by $120 million, "
          "according to a company filing.",
          "Why do we keep making the same mistakes? Perhaps because, as one founder told me, \"the feedback loop "
          "is too slow to learn from.\" You might recognise the pattern.",
          "Here is a long sentence that keeps going and going with clause after clause, piling up qualifications "
          "and asides, and never quite arriving at the point it set out to make, which is itself the point."]
    it = ["La tesi è semplice. Molte aziende non falliscono per mancanza di idee, ma perché non sanno "
          "quali idee contano davvero. Credo che sia questo il punto.",
          "Le vendite sono cresciute del 3,5% nel terzo trimestre, secondo i dati diffusi martedì dalla società.",
          "Perché continuiamo a ripetere gli stessi errori? Forse perché, come mi ha detto un fondatore, "
          "«il ciclo di feedback è troppo lento». Probabilmente lo riconoscerete anche voi."]
    rows = []
    for split, n in [("items", 40), ("later", 6), ("archive_unread", 10)]:
        for i in range(n):
            lang = "it" if i % 4 == 0 else "en"
            pool = it if lang == "it" else en
            k = int(rng.integers(1, 60)) if i % 9 else 0
            text = "\n\n".join(pool[j] for j in rng.integers(0, len(pool), size=k))
            if i % 11 == 5:
                text = "Just a short tweet with a link."
            nwords = len(text.split())
            rows.append(dict(
                id=f"{split}-{i}", url=f"https://example{i % 5}.com/a/{i}", source_url=None,
                title=f"Title {i} {'saggio' if lang == 'it' else 'essay'}", author=f"Author {i % 3}",
                site_name=f"Site {i % 5}", source="reader", category="article", location="archive",
                word_count=nwords, published_date=None, saved_at=pd.Timestamp("2026-01-01", tz="UTC"),
                reading_progress=0.0, html="", text=text, n_words=nwords,
                n_headings=int(rng.integers(0, 5)), n_lists=int(rng.integers(0, 3)),
                n_list_items=int(rng.integers(0, 10)), n_links=int(rng.integers(0, 20)),
                n_images=int(rng.integers(0, 4)), n_blockquotes=int(rng.integers(0, 2)),
                short=nwords < 150, lang=lang,
                label=int(rng.integers(0, 3)) if split == "items" else None,
                label_at=pd.Timestamp("2026-01-01", tz="UTC") if split == "items" else None,
                has_highlight=False, is_favorite=False,
            ))
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["items", "later", "archive_unread"]:
        part = df[df["id"].str.startswith(split)]
        if split != "items":
            part = part.drop(columns=["label", "label_at", "has_highlight", "is_favorite"])
        part.to_parquet(out / f"{split}.parquet", index=False)


ALL_SETS = ["A_meta", "D_stats", "C_wegmann", "C_styledistance", "B_content"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--archive-sample", type=int, default=None,
                    help="embed (B, C) only this many seeded-random archive_unread items")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--synthetic", type=Path, default=None,
                    help="write a toy dataset to DIR/data and features to DIR/features")
    args = ap.parse_args(argv)

    data_dir, feat_dir = common.DATA, common.FEATURES
    if args.synthetic:
        data_dir, feat_dir = args.synthetic / "data", args.synthetic / "features"
        make_synthetic(data_dir)
    df = load_all(data_dir)
    print(f"loaded {len(df)} docs: {df['_split'].value_counts().to_dict()}")
    embed_ids = archive_sample_ids(df, args.archive_sample) if args.archive_sample else None
    if embed_ids is not None:
        print(f"embedding {len(embed_ids)} docs (archive_unread sampled to {args.archive_sample})")
    if args.check:
        check(df, feat_dir, args.sets, embed_ids)
    else:
        run(df, feat_dir, args.sets, args.force, embed_ids)


if __name__ == "__main__":
    sys.exit(main())
