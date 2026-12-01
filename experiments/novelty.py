"""Novelty to the owner: how much of an item the owner has already read, as feature block N.

    uv run python novelty.py build      # history corpus, bge-m3 chunk embeddings (cached), features/N_novelty.parquet
    uv run python novelty.py check      # sanity checks (distributions, duplicates, time-leak assertions, examples)
    uv run python novelty.py evaluate   # ablations on the three schemes, univariate AUCs, targeted check
    uv run python novelty.py all        # the three in order

Reads only cached Readwise pages under data/raw/ (no API calls of any kind).

History corpus H: every document (highlight / note categories excluded) the owner plausibly read:
archived with reading_progress >= 0.5, or with at least one highlight (archive or Later), plus every
labelled item (as history for OTHER items). Read time = first_opened_at, else last_opened_at, else
last_moved_at.

For an item with time t (its own read time; NOW for Later items), H(t) = history docs with read time
strictly < t, minus the item itself and its duplicates (same normalised URL, or the same normalised
title, 4+ characters, with doc cosine >= DUP_TITLE_COS). An item's own highlights, reading progress and favourite never
feed its own features: highlights are used only when created before t and not on the item or its
duplicates; reading progress only decides whether OTHER documents are in H.

Features (features/N_novelty.parquet, keyed by id):
  nov_max_doc, nov_top5, nov_top20   max / mean top-5 / mean top-20 doc-vector cosine to H(t)
  nov_new_share_{p999,q25,q50}       share of the item's chunks whose best chunk match in H(t) is below tau
                                     (p999: 99.9th pct of random cross-document chunk-pair cosine; q25 / q50:
                                     quartile / median of every item chunk's best-match cosine, label-free)
  nov_hl_max, nov_hl_top5            item chunks vs highlight texts created before t (max; mean of top 5)
  nov_recent30                       H(t) docs read in the 30 days before t with doc cosine > tau_doc
  log_history_size                   log1p(|H(t)|), a control: the history grows over time
Relevance and the novelty x relevance interactions depend on labels and are computed inside each
training fold by NovThreshold (evaluate step), never precomputed.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit

import numpy as np
import pandas as pd

import common

RAW = common.DATA / "raw"
FEAT = common.FEATURES
RESULTS = common.ROOT / "results"
SEED = common.SEED
NON_DOCS = {"highlight", "note"}
DUP_TITLE_COS = 0.85
TAU_PCTS = {"p999": 99.9}  # random cross-document chunk pairs (p90 / p99 were tried: ~0 for almost every item)
BEST_QS = {"q25": 25.0, "q50": 50.0}  # quantiles of the best-match similarity of all item chunks (label-free)
MAIN_TAU = "q50"
TAU_DOC_PCT = 95.0
RECENT_DAYS = 30

HIST_PATH = FEAT / "N_history.parquet"  # metadata of every embedded doc (history + items)
DOCVEC_PATH = FEAT / "N_docvecs.npy"
CHUNKVEC_PATH = FEAT / "N_chunkvecs.npy"
CHUNKIDX_PATH = FEAT / "N_chunk_index.parquet"
HL_PATH = FEAT / "N_highlights.parquet"
HLVEC_PATH = FEAT / "N_hlvecs.npy"
OUT_PATH = FEAT / "N_novelty.parquet"
TAU_PATH = FEAT / "N_thresholds.json"

NOV_COLS = ["nov_max_doc", "nov_top5", "nov_top20"] + [f"nov_new_share_{k}" for k in list(TAU_PCTS) + list(BEST_QS)] + \
           ["nov_hl_max", "nov_hl_top5", "nov_recent30", "log_history_size"]


# =============================================================================== step 1: history


def load_raw(name: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(str(RAW / name / "page_*.json"))):
        out += json.loads(open(p).read())["results"]
    return out


def is_doc(x: dict) -> bool:
    return not x.get("parent_id") and x.get("category") not in NON_DOCS


def norm_url(u) -> str:
    if not isinstance(u, str) or not u.strip():
        return ""
    s = urlsplit(u.strip())
    if s.scheme == "mailto":
        return u.strip().lower()
    host = s.netloc.lower().removeprefix("www.")
    if host in ("read.readwise.io", "readwise.io"):
        return ""  # Reader's own URL: unique per document, says nothing about the source
    q = urlencode([(k, v) for k, v in parse_qsl(s.query) if not k.lower().startswith(("utm_", "ref", "mc_", "fbclid", "gclid"))])
    return f"{host}{s.path.rstrip('/')}" + (f"?{q}" if q else "")


def norm_title(t) -> str:
    t = re.sub(r"[^\w\s]", "", (t or "").lower())
    return re.sub(r"\s+", " ", t).strip()


def read_time(x: dict):
    for f in ("first_opened_at", "last_opened_at", "last_moved_at"):
        if x.get(f):
            return x[f], f
    return None, "none"


def build_history() -> tuple[pd.DataFrame, dict]:
    """One row per embedded doc: history docs plus every labelled and Later item (items need vectors too)."""
    import fetch  # html_to_text only; no network

    arch = {x["id"]: x for x in load_raw("archive") if is_doc(x)}
    later = {x["id"]: x for x in load_raw("later") if is_doc(x)}
    labelled_raw = {}
    for tag in ("score-high", "score-medium", "score-low"):
        for x in load_raw(tag):
            labelled_raw[x["id"]] = x
    hls = load_raw("highlights")
    hl_parents = pd.Series([h.get("parent_id") for h in hls]).value_counts()

    items = pd.read_parquet(common.DATA / "items.parquet")
    later_df = pd.read_parquet(common.DATA / "later.parquet")
    lab_ids, later_ids = set(items["id"]), set(later_df["id"])

    rows, stats = [], {}
    in_hist = {}
    for i, x in arch.items():
        rp = float(x.get("reading_progress") or 0)
        nh = int(hl_parents.get(i, 0))
        in_hist[i] = (rp >= 0.5) or nh > 0 or i in lab_ids
    for i in later:
        in_hist[i] = int(hl_parents.get(i, 0)) > 0 or i in lab_ids
    for i in lab_ids:
        in_hist[i] = True
    stats["archive_docs"] = len(arch)
    stats["archive_rp_ge_05"] = int(sum(float(x.get("reading_progress") or 0) >= 0.5 for x in arch.values()))
    stats["archive_with_highlight"] = int(sum(int(hl_parents.get(i, 0)) > 0 for i in arch))
    stats["later_with_highlight"] = int(sum(int(hl_parents.get(i, 0)) > 0 for i in later))
    stats["labelled_not_otherwise_read"] = int(sum(
        1 for i in lab_ids if not (i in arch and (float(arch[i].get("reading_progress") or 0) >= 0.5 or int(hl_parents.get(i, 0)) > 0))))

    text_by_id = dict(zip(items["id"], items["text"])) | dict(zip(later_df["id"], later_df["text"]))
    universe = {i for i, v in in_hist.items() if v} | lab_ids | later_ids
    t0 = time.time()
    for n, i in enumerate(sorted(universe)):
        x = labelled_raw.get(i) or arch.get(i) or later.get(i)
        if x is None:
            raise KeyError(i)
        if i in text_by_id:
            text = text_by_id[i] or ""
        else:
            text, _ = fetch.html_to_text(x.get("html_content") or "")
        rt, rt_src = read_time(x)
        rows.append(dict(
            id=i, title=x.get("title") or "", site_name=x.get("site_name") or "", category=x.get("category") or "",
            url=x.get("source_url") or x.get("url") or "", norm_url=norm_url(x.get("source_url") or x.get("url")),
            norm_title=norm_title(x.get("title")), read_time=rt, read_time_src=rt_src,
            saved_at=x.get("saved_at"), reading_progress=float(x.get("reading_progress") or 0),
            n_highlights=int(hl_parents.get(i, 0)), in_history=bool(in_hist.get(i, False)),
            is_labelled=i in lab_ids, is_later=i in later_ids, location=x.get("location"),
            text=text, n_words=len(text.split()),
        ))
        if (n + 1) % 1000 == 0:
            print(f"  text: {n + 1}/{len(universe)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["read_time"] = pd.to_datetime(df["read_time"], utc=True, format="ISO8601")
    df["saved_at"] = pd.to_datetime(df["saved_at"], utc=True, format="ISO8601")
    h = df[df["in_history"]]
    stats["history_docs"] = int(len(h))
    stats["history_read_time_src"] = h["read_time_src"].value_counts().to_dict()
    stats["history_no_usable_time"] = int(h["read_time"].isna().sum())
    stats["history_opened_before_saved"] = int((h["read_time"] < h["saved_at"] - pd.Timedelta(minutes=1)).sum())
    stats["history_empty_text"] = int((h["n_words"] == 0).sum())
    stats["history_read_time_range"] = [str(h["read_time"].min()), str(h["read_time"].max())]
    stats["history_by_year"] = {str(k): int(v) for k, v in h["read_time"].dt.year.value_counts().sort_index().items()}
    stats["highlights"] = len(hls)
    stats["highlight_parents"] = int(len(hl_parents))
    stats["highlight_parents_not_cached"] = int(sum(1 for p in hl_parents.index if p not in arch and p not in later))
    stats["embedded_docs"] = int(len(df))
    return df, stats, hls


# =============================================================================== step 2: embeddings


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer

    import features as fx

    spec = fx.SPECS["B_content"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(spec.model_id, device=device)
    model.max_seq_length = min(model.max_seq_length, spec.max_tokens + 96)  # as features.build_embeddings
    if device == "mps":
        model.half()
    return model, spec


def embed_docs(df: pd.DataFrame, model, spec, group: int = 400):
    """Exactly features.py's B_content chunking; returns (doc vectors, chunk vectors fp16, chunk owner index)."""
    import features as fx

    tok = model.tokenizer
    docvecs, chunkvecs, owners = [], [], []
    rows = list(df[["id", "text", "title", "n_words", "site_name"]].itertuples(index=False))
    t0 = time.time()
    for g in range(0, len(rows), group):
        batch = rows[g:g + group]
        all_chunks, owner = [], []
        for k, r in enumerate(batch):
            chunks, _ = fx.doc_chunks(r, spec, tok)
            all_chunks += chunks
            owner += [g + k] * len(chunks)
        emb = model.encode(all_chunks, batch_size=spec.batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        owner = np.asarray(owner)
        loc = owner - g
        sums = np.zeros((len(batch), emb.shape[1]), dtype=np.float64)
        np.add.at(sums, loc, emb.astype(np.float64))
        sums /= np.bincount(loc, minlength=len(batch))[:, None]
        sums /= np.linalg.norm(sums, axis=1, keepdims=True)
        docvecs.append(sums.astype(np.float32))
        chunkvecs.append(emb.astype(np.float16))
        owners.append(owner)
        el = time.time() - t0
        done = g + len(batch)
        print(f"  embed: {done}/{len(rows)} docs, {el:.0f}s, ETA {el / done * (len(rows) - done):.0f}s", flush=True)
    return np.vstack(docvecs), np.vstack(chunkvecs), np.concatenate(owners)


def embed_highlights(hls: list[dict], model) -> tuple[pd.DataFrame, np.ndarray]:
    h = pd.DataFrame([{"hl_id": x["id"], "parent_id": x.get("parent_id"), "created_at": x.get("created_at"),
                       "text": (x.get("content") or "").strip()} for x in hls])
    h = h[h["text"] != ""].reset_index(drop=True)
    h["created_at"] = pd.to_datetime(h["created_at"], utc=True, format="ISO8601")
    vec = model.encode(h["text"].tolist(), batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=False).astype(np.float32)
    return h, vec


# =============================================================================== step 3: features


@dataclass
class Corpus:
    meta: pd.DataFrame  # all embedded docs, row i <-> docvecs[i]
    docvecs: np.ndarray
    chunkvecs: np.ndarray
    chunk_owner: np.ndarray  # row index into meta
    hl: pd.DataFrame
    hlvecs: np.ndarray


def load_corpus() -> Corpus:
    meta = pd.read_parquet(HIST_PATH)
    return Corpus(meta, np.load(DOCVEC_PATH), np.load(CHUNKVEC_PATH),
                  pd.read_parquet(CHUNKIDX_PATH)["owner"].to_numpy(), pd.read_parquet(HL_PATH), np.load(HLVEC_PATH))


def thresholds(c: Corpus) -> dict:
    """Label-free thresholds from random cross-document pairs within the history."""
    rng = np.random.default_rng(SEED)
    hist_rows = np.where(c.meta["in_history"].to_numpy())[0]
    in_hist_chunk = np.isin(c.chunk_owner, hist_rows)
    ch = np.where(in_hist_chunk)[0]
    a, b = rng.choice(ch, 300_000), rng.choice(ch, 300_000)
    ok = c.chunk_owner[a] != c.chunk_owner[b]
    a, b = a[ok], b[ok]
    cs = np.einsum("ij,ij->i", c.chunkvecs[a].astype(np.float32), c.chunkvecs[b].astype(np.float32))
    da, db = rng.choice(hist_rows, 300_000), rng.choice(hist_rows, 300_000)
    ok = da != db
    ds = np.einsum("ij,ij->i", c.docvecs[da[ok]], c.docvecs[db[ok]])
    out = {"chunk_pair_pct": {k: float(np.percentile(cs, p)) for k, p in [("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99), ("p999", 99.9)]},
           "doc_pair_pct": {k: float(np.percentile(ds, p)) for k, p in [("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99)]}}
    out["tau"] = {k: float(np.percentile(cs, p)) for k, p in TAU_PCTS.items()}
    out["tau_doc"] = float(np.percentile(ds, TAU_DOC_PCT))
    out["tau_doc_pct"] = TAU_DOC_PCT
    return out


def item_table(c: Corpus, now: pd.Timestamp) -> pd.DataFrame:
    m = c.meta
    it = m[m["is_labelled"] | m["is_later"]].copy()
    # Labelled items: their own read time. Later items (not labelled): now.
    it["t"] = np.where(it["is_labelled"], it["read_time"], now)
    it["t"] = pd.to_datetime(it["t"], utc=True)
    it["row"] = it.index.to_numpy()
    return it.reset_index(drop=True)


def compute_features(c: Corpus, tau: dict, now: pd.Timestamp, assert_leak: bool = True):
    m = c.meta
    H = np.where(m["in_history"].to_numpy())[0]  # rows of history docs
    rt_H = m["read_time"].to_numpy()[H].astype("datetime64[ns]").astype(np.int64)
    it = item_table(c, now)
    I = it["row"].to_numpy()
    t_I = it["t"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    nI, nH = len(I), len(H)

    # ---- doc-level similarities and the allowed mask
    S = c.docvecs[I] @ c.docvecs[H].T  # nI x nH
    allowed = rt_H[None, :] < t_I[:, None]
    allowed &= I[:, None] != H[None, :]
    url_I, url_H = m["norm_url"].to_numpy()[I], m["norm_url"].to_numpy()[H]
    tit_I, tit_H = m["norm_title"].to_numpy()[I], m["norm_title"].to_numpy()[H]
    dup_url = (url_I[:, None] == url_H[None, :]) & (url_I[:, None] != "")
    long_title = np.array([len(t) >= 4 for t in tit_I])
    dup_title = (tit_I[:, None] == tit_H[None, :]) & long_title[:, None] & (S >= DUP_TITLE_COS)
    dup = dup_url | dup_title
    dup[I[:, None] == H[None, :]] = True
    excluded_dups = int((dup & (rt_H[None, :] < t_I[:, None]) & (I[:, None] != H[None, :])).sum())
    allowed &= ~dup
    if assert_leak:
        assert not (allowed & (rt_H[None, :] >= t_I[:, None])).any(), "time leak in H(t)"
        assert not (allowed & (I[:, None] == H[None, :])).any(), "item in its own history"

    Sm = np.where(allowed, S, -np.inf)
    size = allowed.sum(1)
    top = -np.sort(-Sm, axis=1)[:, :20]
    top = np.where(np.isfinite(top), top, np.nan)
    with np.errstate(invalid="ignore"):
        f = pd.DataFrame({"id": it["id"]})
        f["nov_max_doc"] = top[:, 0]
        f["nov_top5"] = np.nanmean(top[:, :5], axis=1) if nH else np.nan
        f["nov_top20"] = np.nanmean(top[:, :20], axis=1) if nH else np.nan
    nn = np.argmax(Sm, axis=1)
    f["nn_id"] = np.where(size > 0, m["id"].to_numpy()[H[nn]], None)
    f["nn_title"] = np.where(size > 0, m["title"].to_numpy()[H[nn]], None)
    if assert_leak:
        ok = size > 0
        assert (rt_H[nn[ok]] < t_I[ok]).all()
    recent = allowed & (rt_H[None, :] >= (t_I - RECENT_DAYS * 86400 * 10**9)[:, None]) & (S > tau["tau_doc"])
    f["nov_recent30"] = recent.sum(1).astype(float)
    f["log_history_size"] = np.log1p(size)

    # ---- chunk-level: best match of each item chunk among H(t) chunks
    hist_pos = np.full(len(m), -1)
    hist_pos[H] = np.arange(nH)
    hchunk = np.where(hist_pos[c.chunk_owner] >= 0)[0]
    HC = c.chunkvecs[hchunk].astype(np.float32)
    hc_doc = hist_pos[c.chunk_owner[hchunk]]  # column in allowed
    item_pos = np.full(len(m), -1)
    item_pos[I] = np.arange(nI)
    ichunk = np.where(item_pos[c.chunk_owner] >= 0)[0]
    ic_item = item_pos[c.chunk_owner[ichunk]]
    best = np.full(len(ichunk), -np.inf, dtype=np.float32)
    best_doc = np.full(len(ichunk), -1)
    t0 = time.time()
    B = 512
    for s in range(0, len(ichunk), B):
        sl = slice(s, s + B)
        sims = c.chunkvecs[ichunk[sl]].astype(np.float32) @ HC.T
        mask = allowed[ic_item[sl]][:, hc_doc]
        sims[~mask] = -np.inf
        j = np.argmax(sims, axis=1)
        best[sl] = sims[np.arange(len(j)), j]
        best_doc[sl] = np.where(np.isfinite(best[sl]), hc_doc[j], -1)
    print(f"  chunk matching: {len(ichunk)} item chunks x {len(hchunk)} history chunks in {time.time() - t0:.0f}s", flush=True)
    if assert_leak:
        ok = best_doc >= 0
        assert (rt_H[best_doc[ok]] < t_I[ic_item[ok]]).all(), "time leak in chunk matching"
    fin = best[np.isfinite(best)]
    for k, q in BEST_QS.items():
        tau["tau"][k] = float(np.percentile(fin, q))
    for k, v in tau["tau"].items():
        new = np.where(np.isfinite(best), best < v, True).astype(float)  # no history at all: everything is new
        f[f"nov_new_share_{k}"] = np.bincount(ic_item, weights=new, minlength=nI) / np.bincount(ic_item, minlength=nI)
    f["chunk_best_mean"] = np.bincount(ic_item, weights=np.where(np.isfinite(best), best, 0), minlength=nI) / np.bincount(ic_item, minlength=nI)

    # ---- highlights created before t, not on the item or its duplicates
    hl = c.hl
    hl_t = hl["created_at"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    hS = c.chunkvecs[ichunk].astype(np.float32) @ c.hlvecs.T  # item chunks x highlights
    order = np.argsort(ic_item, kind="stable")
    starts = np.searchsorted(ic_item[order], np.arange(nI))
    hmax = np.maximum.reduceat(hS[order], starts, axis=0)  # nI x nHL: best chunk per highlight
    id2row = dict(zip(m["id"], m.index))
    parent_row = np.array([id2row.get(p, -1) for p in hl["parent_id"]])
    parent_hpos = np.where(parent_row >= 0, hist_pos[np.maximum(parent_row, 0)], -1)
    hl_ok = hl_t[None, :] < t_I[:, None]
    own = (hl["parent_id"].to_numpy()[None, :] == it["id"].to_numpy()[:, None])
    # parent is a duplicate of the item (same URL / same title) -> excluded too
    dup_parent = np.zeros_like(hl_ok)
    has = parent_hpos >= 0
    dup_parent[:, has] = dup[:, parent_hpos[has]]
    hl_ok &= ~own & ~dup_parent
    if assert_leak:
        assert not (hl_ok & own).any()
        assert not (hl_ok & (hl_t[None, :] >= t_I[:, None])).any()
    hm = np.where(hl_ok, hmax, -np.inf)
    htop = -np.sort(-hm, axis=1)[:, :5]
    htop = np.where(np.isfinite(htop), htop, np.nan)
    with np.errstate(invalid="ignore"):
        f["nov_hl_max"] = htop[:, 0]
        f["nov_hl_top5"] = np.nanmean(htop, axis=1)
    f["n_highlights_before"] = hl_ok.sum(1)
    f["t"] = it["t"].to_numpy()
    f["is_labelled"] = it["is_labelled"].to_numpy()
    f["is_later"] = it["is_later"].to_numpy()
    info = {"n_items": int(nI), "n_history": int(nH), "excluded_duplicates_pairs": excluded_dups,
            "items_with_empty_history": int((size == 0).sum()), "item_chunks": int(len(ichunk)), "history_chunks": int(len(hchunk))}
    return f, info


# =============================================================================== build


def cmd_build(args) -> None:
    FEAT.mkdir(exist_ok=True)
    if HIST_PATH.exists() and DOCVEC_PATH.exists() and CHUNKVEC_PATH.exists() and HL_PATH.exists() and not args.force:
        print("embeddings cached; recomputing features only (use --force to rebuild)")
        stats = json.loads((RESULTS / "novelty_build.json").read_text())["history"]
    else:
        print("Step 1: history corpus")
        df, stats, hls = build_history()
        print(json.dumps(stats, indent=1, default=str))
        print("Step 2: embeddings")
        model, spec = load_model()
        docvecs, chunkvecs, owner = embed_docs(df, model, spec)
        h, hv = embed_highlights(hls, model)
        df.drop(columns=["text"]).to_parquet(HIST_PATH, index=False)
        np.save(DOCVEC_PATH, docvecs)
        np.save(CHUNKVEC_PATH, chunkvecs)
        pd.DataFrame({"owner": owner}).to_parquet(CHUNKIDX_PATH, index=False)
        h.drop(columns=["text"]).assign(text=h["text"].str.slice(0, 300)).to_parquet(HL_PATH, index=False)
        np.save(HLVEC_PATH, hv)
        stats["highlights_embedded"] = int(len(h))
    c = load_corpus()
    # reproduce B_content for labelled items (same chunking, same model): cosine should be ~1
    b = pd.read_parquet(FEAT / "B_content.parquet")
    ecols = [x for x in b.columns if re.fullmatch(r"e\d+", x)]
    bb = b.set_index("id").reindex(c.meta.loc[c.meta["is_labelled"], "id"])[ecols].to_numpy()
    mine = c.docvecs[c.meta["is_labelled"].to_numpy()]
    rep = np.einsum("ij,ij->i", bb, mine)
    print(f"B_content reproduction on labelled items: cosine min {rep.min():.4f}, median {np.median(rep):.5f}")
    tau = thresholds(c)
    now = pd.Timestamp(max(c.meta["saved_at"].max(), c.meta["read_time"].max())) + pd.Timedelta(seconds=1)
    f, info = compute_features(c, tau, now)
    TAU_PATH.write_text(json.dumps(tau, indent=2))
    print("thresholds:", json.dumps(tau))
    f.to_parquet(OUT_PATH, index=False)
    out = {"history": stats, "features": info, "thresholds": tau, "now": str(now),
           "b_content_reproduction": {"min": float(rep.min()), "median": float(np.median(rep))}}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "novelty_build.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(info))
    print(f"wrote {OUT_PATH} ({len(f)} rows)")


# =============================================================================== check


def cmd_check(args) -> None:
    c = load_corpus()
    f = pd.read_parquet(OUT_PATH)
    tau = json.loads(TAU_PATH.read_text())
    m = c.meta.set_index("id")
    items = pd.read_parquet(common.DATA / "items.parquet", columns=["id", "label", "title", "site_name"])
    lab = f[f["is_labelled"]].merge(items, on="id")
    out = {}
    pd.set_option("display.width", 200)
    desc = f.loc[f["is_labelled"], NOV_COLS].describe(percentiles=[0.1, 0.5, 0.9]).T
    print("Labelled-item feature distributions:\n", desc.round(3).to_string())
    out["distribution_labelled"] = desc.round(4).to_dict("index")
    desc_l = f.loc[f["is_later"] & ~f["is_labelled"], NOV_COLS].describe(percentiles=[0.1, 0.5, 0.9]).T
    out["distribution_later"] = desc_l.round(4).to_dict("index")
    print("Later-item distributions:\n", desc_l.round(3).to_string())
    out["corr_spearman_labelled"] = f.loc[f["is_labelled"], NOV_COLS].corr("spearman").round(2).to_dict()

    # Time-leak re-check from scratch on the saved nearest neighbours.
    t_nn = m["read_time"].reindex(f["nn_id"]).to_numpy()
    ok = f["nn_id"].notna().to_numpy()
    assert (pd.to_datetime(t_nn[ok], utc=True) < pd.to_datetime(f["t"].to_numpy()[ok], utc=True)).all()
    assert not (f["nn_id"] == f["id"]).any()
    print("time-leak assertions passed (also asserted for every masked comparison during build)")

    # Near-duplicates and newsletter repeats: items whose nearest earlier read is a different doc that is
    # nearly the same (cos >= 0.95), and items from recurring same-title series.
    near = lab[lab["nov_max_doc"] >= 0.95]
    out["near_duplicates"] = {"n_labelled_with_earlier_doc_cos_ge_0.95": int(len(near)),
                              "their_new_share_main_median": float(near[f"nov_new_share_{MAIN_TAU}"].median()) if len(near) else None,
                              "all_new_share_main_median": float(lab[f"nov_new_share_{MAIN_TAU}"].median())}
    series = c.meta[c.meta["in_history"]].groupby("norm_title").size()
    series = set(series[(series >= 3) & (series.index.str.len() >= 8)].index)
    ft = f.merge(c.meta[["id", "norm_title", "category"]], on="id")
    rep = ft[ft["norm_title"].isin(series)]
    out["newsletter_repeats"] = {"n_items_in_recurring_title_series": int(len(rep)),
                                 "nov_max_doc_median_series": float(rep["nov_max_doc"].median()),
                                 "nov_max_doc_median_all": float(ft["nov_max_doc"].median()),
                                 f"new_share_{MAIN_TAU}_median_series": float(rep[f"nov_new_share_{MAIN_TAU}"].median()),
                                 f"new_share_{MAIN_TAU}_median_all": float(ft[f"nov_new_share_{MAIN_TAU}"].median())}
    by_cat = ft.groupby("category")[["nov_max_doc", f"nov_new_share_{MAIN_TAU}"]].median().round(3)
    out["median_by_category"] = by_cat.to_dict("index")
    print(json.dumps({k: out[k] for k in ["near_duplicates", "newsletter_repeats"]}, indent=1))
    print(by_cat.to_string())

    def show(d):
        return [{"title": r.title[:80], "site": r.site_name, "label": int(r.label), "nov_max_doc": round(r.nov_max_doc, 3),
                 f"new_share_{MAIN_TAU}": round(getattr(r, f"nov_new_share_{MAIN_TAU}"), 3),
                 "nearest_earlier_read": (r.nn_title or "")[:80], "t": str(r.t)[:10]} for r in d.itertuples()]

    srt = lab.dropna(subset=["nov_max_doc"]).sort_values("nov_max_doc")
    out["least_novel"] = show(srt.tail(5).iloc[::-1])
    out["most_novel"] = show(srt.head(5))
    # also by new_share (chunk view), as max_doc can be saturated by duplicates
    out["least_novel_by_new_share"] = show(lab.sort_values(f"nov_new_share_{MAIN_TAU}").head(5))
    for k in ["least_novel", "most_novel", "least_novel_by_new_share"]:
        print(f"\n{k}:")
        for r in out[k]:
            print("  ", r)
    (RESULTS / "novelty_check.json").write_text(json.dumps(out, indent=2, default=str))


# =============================================================================== evaluate


def _novelty_feature_cols():
    return [f"N__{c}" for c in NOV_COLS]


def make_nov_threshold():
    """Build NovThreshold lazily (imports evaluate/combine, which are heavy)."""
    import combine
    import evaluate as ev
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    def preproc(blocks, cols, pca_k):
        other = tuple(b for b in blocks if b != "N")
        parts = list(combine.make_preprocessor(other, cols, pca_k).transformers) if other else []
        if "N" in blocks:
            parts.append(("N", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), cols["N"]))
        return ColumnTransformer(parts, sparse_threshold=0.0, verbose_feature_names_out=True)

    class NovThreshold(ev.TwoThreshold):
        """TwoThreshold + optional in-fold relevance and novelty x relevance interactions.

        inter: None (plain), "rel" (relevance only, a control), "int" (relevance + interactions).
        Relevance = mean cosine to the training fold's high items minus mean cosine to its low items,
        on the raw bge-m3 doc vectors (unit length, so mean cosine = dot with the class mean). For a
        training item its own vector is left out of its class mean (leave-one-out), so the training
        rows see the same kind of value the test rows do.
        """

        def __init__(self, blocks=("N",), cols=None, C=1.0, pca_k=None, model="lr", inter=None):
            super().__init__(blocks=blocks, cols=cols, C=C, pca_k=pca_k, model=model)
            self.inter = inter

        def _extra(self, X, y=None):
            V = X[self.cols["B"]].to_numpy(dtype=np.float64)
            if y is not None:
                hi, lo = (y == 2), (y == 0)
                self.sum_hi_, self.n_hi_ = V[hi].sum(0), hi.sum()
                self.sum_lo_, self.n_lo_ = V[lo].sum(0), lo.sum()
                self_dot = np.einsum("ij,ij->i", V, V)
                dh, dl = V @ self.sum_hi_, V @ self.sum_lo_
                rh = np.where(hi, (dh - self_dot) / (self.n_hi_ - 1), dh / self.n_hi_)
                rl = np.where(lo, (dl - self_dot) / (self.n_lo_ - 1), dl / self.n_lo_)
            else:
                rh, rl = V @ self.sum_hi_ / self.n_hi_, V @ self.sum_lo_ / self.n_lo_
            rel = (rh - rl)[:, None]
            if self.inter == "rel":
                E = rel
            else:
                Nraw = X[self.cols["N_int"]].to_numpy(dtype=np.float64)
                if y is not None:
                    self.nimp_ = SimpleImputer(strategy="median").fit(Nraw)
                    self.nsc_ = StandardScaler().fit(self.nimp_.transform(Nraw))
                    self.rsc_ = StandardScaler().fit(rel)
                Nz = self.nsc_.transform(self.nimp_.transform(Nraw))
                rz = self.rsc_.transform(rel)
                E = np.hstack([rel, Nz * rz])
            if y is not None:
                self.esc_ = StandardScaler().fit(E)
            return self.esc_.transform(E)

        def _Z(self, X, y=None):
            Z = self.pre_.transform(X)
            if self.inter:
                Z = np.hstack([Z, self._extra(X, y)])
            return Z

        def fit(self, X, y):
            y = np.asarray(y)
            self.pre_ = preproc(self.blocks, self.cols, self.pca_k).fit(X)
            Z = self._Z(X, y)
            self.m_med_ = self._clf().fit(Z, (y >= 1).astype(int))
            self.m_high_ = self._clf().fit(Z, (y == 2).astype(int))
            return self

        def score_items(self, X):
            Z = self._Z(X)
            return self.m_med_.predict_proba(Z)[:, 1] + self.m_high_.predict_proba(Z)[:, 1]

    @dataclass
    class NRow(ev.Row):
        inter: str | None = None

        def make(self, cols, params):
            return NovThreshold(blocks=self.blocks, cols=cols, model=self.model, inter=self.inter, **params)

    return NovThreshold, NRow


def derivative_ids() -> dict[str, str]:
    """The 9 on-topic derivative / promotional misses in results.md (B+L+LLM's 20 worst predicted-high,
    labelled-low), plus the 3 extra ones from B+L's list, read from the hand notes in error_notes.csv."""
    ec = pd.read_csv(RESULTS / "error_cases.csv", dtype=str)
    fp = ec[ec["kind"] == "pred_high_label_low"]
    pat = re.compile(r"on-topic|known essayist|PR flavour|LinkedIn consultant|personal AI essay", re.I)
    nine = fp[fp["note"].fillna("").str.contains(pat)]
    out = dict(zip(nine["id"], nine["title"]))
    notes = pd.read_csv(RESULTS / "error_notes.csv", dtype=str)
    extra = notes[notes["note"].str.contains(r"sponsored newsletter opinion|grand framing but thin|familiar ground", regex=True)]
    items = pd.read_parquet(common.DATA / "items.parquet", columns=["id", "title"]).set_index("id")["title"]
    extra_d = {i: items.get(i, "") for i in extra["id"]}
    return out, extra_d


def cmd_evaluate(args) -> None:
    import combine
    import evaluate as ev
    from sklearn.metrics import roc_auc_score

    NovThreshold, NRow = make_nov_threshold()
    data, frames, cols, blocks = combine.load_data()
    f = pd.read_parquet(OUT_PATH)
    f = f[f["is_labelled"]][["id"] + NOV_COLS].rename(columns={c: f"N__{c}" for c in NOV_COLS})
    keep_main = [c for c in NOV_COLS if not c.startswith("nov_new_share_") or c == f"nov_new_share_{MAIN_TAU}"]
    cols["N"] = [f"N__{c}" for c in keep_main]
    cols["N_int"] = [f"N__{c}" for c in keep_main if c != "log_history_size"]
    data.X = data.X.merge(f, on="id", how="left")
    assert data.X[cols["N"]].notna().any(axis=1).all()
    data.cols = cols
    y = data.items["label"].to_numpy().astype(int)

    # ---- univariate AUCs (features are label-free; relevance excluded, it only exists inside folds)
    uni = []
    for c in NOV_COLS:
        v = data.X[f"N__{c}"].to_numpy()
        ok = ~np.isnan(v)
        ah = roc_auc_score(y[ok] == 2, v[ok])
        al = roc_auc_score(y[ok] == 0, v[ok])
        # partial: AUC of the feature residualised on log_history_size (time control)
        hs = data.X["N__log_history_size"].to_numpy()[ok]
        res = v[ok] - np.polyval(np.polyfit(hs, v[ok], 1), hs) if c != "log_history_size" else v[ok]
        uni.append({"feature": c, "n": int(ok.sum()), "auc_high": ah, "auc_low": al,
                    "sign_high": "+" if ah > 0.5 else "-", "sign_low": "+" if al > 0.5 else "-",
                    "auc_high_resid_hist": roc_auc_score(y[ok] == 2, res), "auc_low_resid_hist": roc_auc_score(y[ok] == 0, res),
                    "mean_high": float(np.nanmean(v[y == 2])), "mean_med": float(np.nanmean(v[y == 1])), "mean_low": float(np.nanmean(v[y == 0]))})
    uni = pd.DataFrame(uni)
    print(uni.round(3).to_string())

    rows = [
        NRow("B+L", ("B", "L")),
        NRow("B+L+LLM", ("B", "L", "E")),
        NRow("N", ("N",)),
        NRow("N+int", ("N",), inter="int"),
        NRow("B+L+N", ("B", "L", "N")),
        NRow("B+L+N+int", ("B", "L", "N"), inter="int"),
        NRow("B+L+LLM+N", ("B", "L", "E", "N")),
        NRow("B+L+LLM+N+int", ("B", "L", "E", "N"), inter="int"),
        NRow("B+L+LLM+rel (control)", ("B", "L", "E"), inter="rel"),
    ]
    res, oofs = {}, {}
    for r in rows:
        r.grid = ev.default_grid(r.blocks)
        s, o = ev.evaluate_row(r, data, args.n_jobs)
        res[r.name], oofs[r.name] = s, o
        safe = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", r.name)).strip("_")
        o.to_parquet(FEAT / f"oof_nov_{safe}.parquet", index=False)

    # tau sensitivity on the main candidate row: swap nov_new_share's tau
    sens = {}
    for k in list(TAU_PCTS) + list(BEST_QS):
        if k == MAIN_TAU:
            continue
        c2 = dict(cols)
        c2["N"] = [x if not x.startswith("N__nov_new_share_") else f"N__nov_new_share_{k}" for x in cols["N"]]
        c2["N_int"] = [x for x in c2["N"] if x != "N__log_history_size"]
        d2 = ev.Data(X=data.X, cols=c2, items=data.items)
        r = NRow(f"B+L+LLM+N (tau={k})", ("B", "L", "E", "N"))
        r.grid = ev.default_grid(r.blocks)
        s, o = ev.evaluate_row(r, d2, args.n_jobs)
        sens[r.name] = s

    # ---- targeted check: where do the derivative on-topic misses rank before and after N?
    nine, extra = derivative_ids()
    ids = data.items["id"].to_numpy()
    idx = pd.Index(ids)
    tc = []
    pct = {}
    for name in ["B+L", "B+L+N", "B+L+N+int", "B+L+LLM", "B+L+LLM+N", "B+L+LLM+N+int"]:
        for sch in ["cv", "lso"]:
            s = ev.oof_mean(oofs[name], sch).reindex(idx)
            pct[(name, sch)] = s.rank(pct=True)
    for i, title in {**nine, **extra}.items():
        r = {"id": i, "title": title[:60], "set": "results.md 9" if i in nine else "B+L extra"}
        for (name, sch), p in pct.items():
            r[f"{name}|{sch}"] = float(p.get(i, np.nan))
        nv = data.X.set_index("id").loc[i]
        r["nov_max_doc_pct"] = float(data.X["N__nov_max_doc"].rank(pct=True)[data.X["id"] == i].iloc[0])
        r[f"new_share_{MAIN_TAU}_pct"] = float(data.X[f"N__nov_new_share_{MAIN_TAU}"].rank(pct=True)[data.X["id"] == i].iloc[0])
        fr = pd.read_parquet(OUT_PATH, columns=["id", "nn_title"]).set_index("id")["nn_title"]
        r["nearest_earlier_read"] = (fr.get(i) or "")[:60]
        tc.append(r)
    tc = pd.DataFrame(tc)
    # how many of all 160 lows rank in the top 25% / how the 20 worst move
    fp20 = {}
    for name in ["B+L+LLM", "B+L+LLM+N", "B+L+LLM+N+int"]:
        p = pct[(name, "cv")]
        lows = p[y == 0]
        fp20[name] = {"lows_in_top_quartile": int((lows > 0.75).sum()), "lows_median_pct": float(lows.median())}
    summ = {}
    for st in ["results.md 9", "B+L extra"]:
        d = tc[tc["set"] == st]
        summ[st] = {col: float(d[col].median()) for col in tc.columns if "|" in col}

    out = {"rows": res, "tau_sensitivity": sens, "univariate": uni.to_dict("records"), "targeted": tc.to_dict("records"),
           "targeted_median_pct": summ, "lows_top_quartile": fp20, "n_cols": cols["N"], "int_cols": cols["N_int"], "main_tau": MAIN_TAU}
    (RESULTS / "novelty_results.json").write_text(json.dumps(out, indent=2, default=str))

    order = [r.name for r in rows] + list(sens)
    allres = {**res, **sens}
    md = ["# Novelty block N: generated tables\n", ev.ablation_tables(allres, order),
          "\n## Selection scores\n", "| Row | Selection | CV AUC-h | CV AUC-l | Time AUC-h | Time AUC-l | LSO AUC-h | LSO AUC-l |", "|---|---|---|---|---|---|---|---|"]
    for n in order:
        s = allres[n]["all"]
        md.append(f"| {n} | {allres[n]['selection_score']:.3f} | {s['cv']['auc_high']['mean']:.3f} | {s['cv']['auc_low']['mean']:.3f} | "
                  f"{s['time']['point']['auc_high']:.3f} | {s['time']['point']['auc_low']:.3f} | {s['lso']['auc_high']['mean']:.3f} | {s['lso']['auc_low']['mean']:.3f} |")
    md += ["\n## Univariate AUCs (all 997 labelled items)\n", ev.md_table(uni),
           "\n## Targeted check: percentile of each derivative miss (higher = predicted more strongly high)\n", ev.md_table(tc),
           f"\nMedians: `{json.dumps(summ)}`\n", f"\nLows in the top quartile (CV OOF): `{json.dumps(fp20)}`\n"]
    (RESULTS / "novelty_tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-12:]))
    for n in order:
        print(f"{n:<28} sel={allres[n]['selection_score']:.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "check", "evaluate", "all"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=14)
    args = ap.parse_args(argv)
    if args.cmd in ("build", "all"):
        cmd_build(args)
    if args.cmd in ("check", "all"):
        cmd_check(args)
    if args.cmd in ("evaluate", "all"):
        cmd_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
