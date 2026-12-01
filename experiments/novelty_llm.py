"""LLM judge variant v4 "novelty": Claude judges the item after seeing what the reader had already read.

    uv run python novelty_llm.py context            # nearest earlier reads per labelled item -> data/llm/v4_context.parquet
    uv run python novelty_llm.py smoke [--ids ...]  # synchronous test on ~10 items (derivative misses included)
    uv run python novelty_llm.py run                # Message Batch over all 997 labelled items
    uv run python novelty_llm.py features           # features/E_llm_novelty.parquet
    uv run python novelty_llm.py evaluate           # univariate signal, ablations, targeted check -> results/novelty_llm_*.{json,md}

Reuses llm_judge.py (rubric, truncation, metadata, parsing, spend ledger, batch plumbing) and the novelty.py
history corpus (features/N_*): bge-m3 doc vectors, read times, self-exclusion and duplicate rules.

For each labelled item with read time t (novelty.py's definition: first_opened_at, else last_opened_at,
else last_moved_at), the context is its K=5 nearest history docs by bge-m3 doc cosine among docs read
strictly before t, minus the item itself and its duplicates (same normalised URL, or same normalised title
with cosine >= 0.85), exactly as novelty.compute_features masks H(t). Neighbours that duplicate a nearer
neighbour are skipped so the 5 slots are 5 distinct pieces. Each neighbour shows title, site, read date and
either its own highlights created before t (up to ~150 tokens) or its first ~150 tokens of text. No label,
score, reading progress or highlight of the item itself is ever shown; neighbours' labels are never shown.

Budget: this experiment is capped at $8.00 on top of the $16.68 already in data/llm/spend.json, so every
call is pre-checked against EXPERIMENT_CAP_TOTAL = start total + $8.00 (and the project's $25).
Cost arithmetic (written before running; v1 measured $2.77 per 997 items in batch, ~2,070 uncached input
tokens and ~130 output tokens per item):
  extra input per item: 5 neighbours x (~35 tok header + <=150 tok excerpt) + ~80 tok framing ~= 950 tok
  extra output per item: novelty + adds sentence ~= 40 tok
  batch, 997 items: input 997 x 3,020 = 3.0M tok x $1/MTok = $3.01; output 997 x 170 = 0.17M x $5 = $0.85;
  cached prefix reads ~1,400 x 997 x $0.05/MTok = $0.07  ->  ~$3.9 for the full run; smoke ~$0.1.
  Full run fits, so no sampling. Later queue (684 items, ~$2.8) would leave ~$1.4 of the $8.30, under the
  $2 floor, so it is skipped.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import common
import llm_judge as lj
import novelty as nv

VARIANT = "v4"
NAME = "novelty"
K = 5
NEIGH_TOKENS = 150
CTX_PATH = lj.LLM / "v4_context.parquet"
RAW_PATH = lj.RAW / "v4_r1.jsonl"
SMOKE_PATH = lj.RAW / "smoke_v4.jsonl"
OUT_PATH = common.FEATURES / "E_llm_novelty.parquet"
RESULTS = common.ROOT / "results"
START_TOTAL = 16.6763  # data/llm/spend.json total before this experiment
EXPERIMENT_CAP = 8.00
EXPERIMENT_CAP_TOTAL = START_TOTAL + EXPERIMENT_CAP

# --------------------------------------------------------------------------- prompt

NOVELTY_INSTRUCTIONS = """

You will also see a short list of pieces this reader had already read before this item, chosen as the ones closest to it in topic. For each you see its title, site, the date they read it, and either passages they highlighted in it or its opening. Use them to judge how much this item adds for this particular reader. A piece on a topic they read a lot about is not novel just because the topic matters to them; it is novel only if it brings new ideas, evidence, data or framing beyond what those earlier pieces already gave them. Restating, summarising or riffing on the same ideas is not novel. If the earlier pieces are only loosely related, the item can be highly novel.

Two extra JSON fields, placed after writing and before overall:
- adds: one sentence on what is genuinely new here for this reader compared with what they had already read, or "nothing substantial".
- novelty: integer 1-5, how much this item adds beyond what the reader had already read (1 = nothing they had not seen, 3 = some new points, 5 = substantially new ideas, evidence or framing). Judge new ideas, evidence or framing, not merely a new topic.
Let novelty inform your overall rating, p_high and p_low as it would inform the reader's own judgement."""

SYSTEM_TEXT = lj.RUBRIC + NOVELTY_INSTRUCTIONS

USER_TMPL = """Before this, the reader had already read these closely related pieces:

<already_read>
{neighbours}
</already_read>

Judge this item for the reader.

<item>
{article}
</item>

Reply with the JSON object only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "insight": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "originality": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "relevance": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "writing": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "adds": {"type": "string"},
        "novelty": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "overall": {"type": "string", "enum": ["low", "medium", "high"]},
        "p_high": {"type": "integer"},
        "p_low": {"type": "integer"},
    },
    "required": ["reason", "insight", "originality", "relevance", "writing", "adds", "novelty", "overall", "p_high", "p_low"],
    "additionalProperties": False,
}


def system_blocks() -> list[dict]:
    return [{"type": "text", "text": SYSTEM_TEXT, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]


def fmt_neighbours(ctx: list[dict]) -> str:
    parts = []
    for j, n in enumerate(ctx, 1):
        kind = "Passages the reader highlighted" if n["kind"] == "highlights" else "Opening"
        parts.append(f"<piece index=\"{j}\">\nTitle: {n['title'] or '(none)'}\nSite: {n['site'] or '(unknown)'}\n"
                     f"Read on: {n['date']}\n{kind}:\n{n['excerpt']}\n</piece>")
    return "\n".join(parts)


def request_params(row: pd.Series, ctx: list[dict], system: list[dict]) -> dict:
    return {
        "model": lj.MODEL,
        "max_tokens": 800,
        "system": system,
        "thinking": {"type": "between_tools"},
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": USER_TMPL.format(
            neighbours=fmt_neighbours(ctx), article=lj.fmt_article(row, lj.ARTICLE_TOKENS))}],
    }


def parse_message(msg: dict) -> tuple[dict | None, str]:
    out, err = lj.parse_message(msg)
    if out is None:
        return None, err
    raw = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text").strip()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        d = json.loads(m.group(0))
    try:
        out["novelty"] = int(d["novelty"])
        out["adds"] = str(d.get("adds", ""))
    except (KeyError, TypeError, ValueError) as e:
        return None, f"fields:{e}"
    if not 1 <= out["novelty"] <= 5:
        return None, "novelty"
    return out, ""


def check_budget(estimate: float, what: str) -> None:
    s = lj.spent()
    lim = min(EXPERIMENT_CAP_TOTAL, lj.BUDGET)
    if s + estimate > lim:
        sys.exit(f"[budget] refusing {what}: spent ${s:.2f} + estimate ${estimate:.2f} > experiment limit ${lim:.2f}")
    print(f"[budget] {what}: spent ${s:.2f} (experiment so far ${s - START_TOTAL:.2f}), "
          f"conservative estimate ${estimate:.2f}, limit ${lim:.2f}")


def estimate_cost(params_list: list[dict], batch: bool, out_tokens: int = 300) -> float:
    return lj.estimate_cost(params_list, batch, out_tokens)


# --------------------------------------------------------------------------- context: nearest earlier reads


def _raw_docs() -> dict[str, dict]:
    docs = {}
    for name in ("archive", "later", "score-high", "score-medium", "score-low"):
        for x in nv.load_raw(name):
            if nv.is_doc(x):
                docs.setdefault(x["id"], x)
    return docs


def cmd_context(args) -> None:
    import fetch  # html_to_text only; no network

    c = nv.load_corpus()
    m = c.meta
    items = common.load_items()
    H = np.where(m["in_history"].to_numpy())[0]
    rt_H = m["read_time"].to_numpy()[H].astype("datetime64[ns]").astype(np.int64)
    lab = m[m["is_labelled"]]
    I = lab.index.to_numpy()
    assert set(lab["id"]) == set(items["id"])
    t_I = m["read_time"].to_numpy()[I].astype("datetime64[ns]").astype(np.int64)  # novelty.py: labelled t = own read time
    assert m["read_time"].iloc[I].notna().all()

    # Same mask as novelty.compute_features: read strictly before t, not the item, not a duplicate of it.
    S = c.docvecs[I] @ c.docvecs[H].T
    allowed = (rt_H[None, :] < t_I[:, None]) & (I[:, None] != H[None, :])
    url_I, url_H = m["norm_url"].to_numpy()[I], m["norm_url"].to_numpy()[H]
    tit_I, tit_H = m["norm_title"].to_numpy()[I], m["norm_title"].to_numpy()[H]
    dup = (url_I[:, None] == url_H[None, :]) & (url_I[:, None] != "")
    long_title = np.array([len(t) >= 4 for t in tit_I])
    dup |= (tit_I[:, None] == tit_H[None, :]) & long_title[:, None] & (S >= nv.DUP_TITLE_COS)
    allowed &= ~dup
    assert not (allowed & (rt_H[None, :] >= t_I[:, None])).any(), "time leak"
    assert not (allowed & (I[:, None] == H[None, :])).any(), "item in its own history"
    Sm = np.where(allowed, S, -np.inf)
    order = np.argsort(-Sm, axis=1)[:, :40]

    # highlights (full text from raw pages), by parent
    hls = pd.DataFrame([{"parent_id": x.get("parent_id"), "created_at": x.get("created_at"),
                         "text": (x.get("content") or "").strip(), "loc": x.get("location") or 0}
                        for x in nv.load_raw("highlights")])
    hls = hls[hls["text"] != ""]
    hls["created_at"] = pd.to_datetime(hls["created_at"], utc=True, format="ISO8601")
    hl_by_parent = {p: g.sort_values("created_at") for p, g in hls.groupby("parent_id")}

    docs = _raw_docs()
    text_by_id = dict(zip(items["id"], items["text"]))
    text_cache: dict[str, str] = {}

    def text_of(doc_id: str) -> str:
        if doc_id not in text_cache:
            if doc_id in text_by_id:
                text_cache[doc_id] = text_by_id[doc_id] or ""
            else:
                text_cache[doc_id], _ = fetch.html_to_text((docs.get(doc_id) or {}).get("html_content") or "")
        return text_cache[doc_id]

    ids_m, titles_m, sites_m = m["id"].to_numpy(), m["title"].to_numpy(), m["site_name"].to_numpy()
    rt_all = m["read_time"]
    recs = []
    n_hl = n_txt = 0
    t0 = time.time()
    for a in range(len(I)):
        item_id = ids_m[I[a]]
        t_ts = pd.Timestamp(t_I[a], tz="UTC")
        chosen, seen_url, seen_title = [], set(), set()
        for col in order[a]:
            if not np.isfinite(Sm[a, col]) or len(chosen) == K:
                break
            row = H[col]
            u, ti = url_H[col], tit_H[col]
            if (u and u in seen_url) or (len(ti) >= 4 and ti in seen_title):
                continue  # duplicate of a nearer neighbour
            assert rt_H[col] < t_I[a] and row != I[a]
            seen_url.add(u)
            seen_title.add(ti)
            nid = ids_m[row]
            g = hl_by_parent.get(nid)
            excerpt, kind = "", "text"
            if g is not None:
                g = g[g["created_at"] < t_ts]
                assert (g["created_at"] < t_ts).all()
                if len(g):
                    joined = "\n".join(f"- {x}" for x in g["text"])
                    excerpt, _ = lj.truncate(joined, NEIGH_TOKENS)
                    kind = "highlights"
            if not excerpt:
                excerpt, cut = lj.truncate(text_of(nid), NEIGH_TOKENS)
                excerpt = (excerpt or "(no text)") + (" [...]" if cut else "")
                kind = "text"
            n_hl += kind == "highlights"
            n_txt += kind == "text"
            chosen.append({"id": nid, "title": str(titles_m[row] or ""), "site": str(sites_m[row] or ""),
                           "date": str(rt_all.iloc[row].date()), "read_time": str(rt_all.iloc[row]),
                           "cos": round(float(Sm[a, col]), 4), "kind": kind, "excerpt": excerpt})
        assert all(pd.Timestamp(n["read_time"]) < t_ts for n in chosen)
        assert item_id not in {n["id"] for n in chosen}
        recs.append({"id": item_id, "t": str(t_ts), "n_neigh": len(chosen), "context": json.dumps(chosen)})
        if (a + 1) % 200 == 0:
            print(f"  {a + 1}/{len(I)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(recs)
    df.to_parquet(CTX_PATH, index=False)
    print(f"wrote {CTX_PATH}: {len(df)} items, neighbours per item min {df['n_neigh'].min()}, "
          f"{n_hl} highlight excerpts, {n_txt} text excerpts")


def load_context() -> dict[str, list[dict]]:
    df = pd.read_parquet(CTX_PATH)
    return {r.id: json.loads(r.context) for r in df.itertuples()}


# --------------------------------------------------------------------------- smoke / run


def default_smoke_ids(items: pd.DataFrame) -> list[str]:
    nine, _ = nv.derivative_ids()
    titles = items.set_index("id")["title"]
    der = sorted(nine, key=lambda i: titles[i])[:4]
    ec = pd.read_csv(RESULTS / "error_cases.csv", dtype=str)
    rng = np.random.default_rng(common.SEED)
    # highs the model ranked near the top (correct) + a few others
    oof = pd.read_parquet(common.FEATURES / "oof_B_L_LLM.parquet")
    s = oof[oof["scheme"].str.startswith("cv")].groupby("id")["score"].mean()
    hi = items[(items["label"] == 2) & ~items["short"].astype(bool)].set_index("id")
    top_hi = s.reindex(hi.index).sort_values(ascending=False).head(40).index.tolist()
    picks = der + list(rng.choice(top_hi, 3, replace=False))
    for lab in (1, 0):
        pool = items[(items["label"] == lab) & ~items["short"].astype(bool) & ~items["id"].isin(ec["id"])]["id"].tolist()
        picks += list(rng.choice(pool, 2 if lab == 1 else 1, replace=False))
    return picks


def cmd_smoke(args) -> None:
    items = common.load_items()
    ctx = load_context()
    ids = args.ids or default_smoke_ids(items)
    sub = items.set_index("id").loc[ids].reset_index()
    system = system_blocks()
    plist = [request_params(r, ctx[r["id"]], system) for _, r in sub.iterrows()]
    check_budget(estimate_cost(plist, batch=False), f"smoke v4 x{len(plist)}")
    v1 = pd.read_parquet(common.FEATURES / "E_llm_rubric.parquet").set_index("id")
    cl = lj.client()
    with SMOKE_PATH.open("a") as f:
        for (_, row), p in zip(sub.iterrows(), plist):
            msg = lj.sync_call(cl, p, "smoke v4")
            parsed, err = parse_message(msg)
            u = msg.get("usage") or {}
            v = v1.loc[row["id"]]
            print(f"\n== {row['title'][:70]} | {row['site_name']} | label={lj.LABELS[int(row['label'])]}")
            print(f"   usage in={u.get('input_tokens')} cr={u.get('cache_read_input_tokens')} cw={u.get('cache_creation_input_tokens')} "
                  f"out={u.get('output_tokens')} stop={msg.get('stop_reason')} err={err}")
            print("   neighbours:", " | ".join(f"{n['title'][:45]} ({n['date']}, {n['kind'][0]}, {n['cos']:.2f})" for n in ctx[row["id"]]))
            if parsed:
                print(f"   v4: novelty={parsed['novelty']} score={parsed['p_high'] - parsed['p_low']:+.0f} overall={parsed['overall']} "
                      f"orig={parsed['originality']} | v1: score={v['score']:+.0f} orig={v['originality']}")
                print(f"   adds: {parsed['adds']}")
                print(f"   reason: {parsed['reason']}")
            f.write(json.dumps({"id": row["id"], "variant": VARIANT, "message": msg, "parsed": parsed, "error": err}) + "\n")


def cmd_run(args) -> None:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    items = common.load_items()
    if args.ids_file:
        keep = set(json.loads(open(args.ids_file).read()))
        items = items[items["id"].isin(keep)]
    ctx = load_context()
    done = {k for k, v in lj.read_raw(RAW_PATH).items() if v.get("parsed")}
    todo = items[~items["id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    key = RAW_PATH.stem
    batches = json.loads(lj.BATCHES_FILE.read_text()) if lj.BATCHES_FILE.exists() else {}
    system = system_blocks()
    params = {r["id"]: request_params(r, ctx[r["id"]], system) for _, r in todo.iterrows()}
    cl = lj.client()
    bid = batches.get(key, {}).get("pending")
    if bid is None and params:
        est = estimate_cost(list(params.values()), batch=True)
        check_budget(est, f"batch {key} x{len(params)}")
        reqs = [Request(custom_id=i, params=MessageCreateParamsNonStreaming(**p)) for i, p in params.items()]
        b = cl.messages.batches.create(requests=reqs)
        bid = b.id
        batches.setdefault(key, {"history": []})
        batches[key]["pending"] = bid
        batches[key]["history"].append(bid)
        lj.save_batches(key, batches[key])
        print(f"submitted {bid} with {len(reqs)} requests", flush=True)
    if bid is None:
        print("nothing to do")
        return
    while True:
        b = cl.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        rc = b.request_counts
        print(f"{datetime.now():%H:%M:%S} {bid} processing={rc.processing} succeeded={rc.succeeded} errored={rc.errored}", flush=True)
        time.sleep(60)
    usages, failed, n_ok = [], [], 0
    with RAW_PATH.open("a") as f:
        for res in cl.messages.batches.results(bid):
            r = res.to_dict()
            cid = r["custom_id"]
            if r["result"]["type"] == "succeeded":
                msg = r["result"]["message"]
                usages.append(msg.get("usage") or {})
                parsed, err = parse_message(msg)
                f.write(json.dumps({"id": cid, "variant": VARIANT, "run": 1, "batch": bid, "message": msg,
                                    "parsed": parsed, "error": err}) + "\n")
                n_ok += bool(parsed)
                if not parsed:
                    failed.append((cid, err))
            else:
                failed.append((cid, r["result"]["type"]))
                f.write(json.dumps({"id": cid, "variant": VARIANT, "run": 1, "batch": bid, "result": r["result"],
                                    "parsed": None, "error": r["result"]["type"]}) + "\n")
    lj.record_spend(f"batch {key} {bid}", usages, batch=True)
    batches[key]["pending"] = None
    lj.save_batches(key, batches[key])
    print(f"collected {n_ok} parsed, {len(failed)} failed: {failed[:10]}")
    if failed:
        check_budget(estimate_cost([params[c] for c, _ in failed if c in params], batch=False) * 2, "retries")
        with RAW_PATH.open("a") as f:
            for cid, err in failed:
                if cid not in params:
                    continue
                for _ in range(2):
                    try:
                        msg = lj.sync_call(cl, params[cid], f"retry {key}")
                    except Exception as e:  # noqa: BLE001
                        print(f"retry {cid} failed: {e!r}")
                        continue
                    parsed, err2 = parse_message(msg)
                    f.write(json.dumps({"id": cid, "variant": VARIANT, "run": 1, "batch": "sync-retry", "message": msg,
                                        "parsed": parsed, "error": err2, "first_error": err}) + "\n")
                    print(f"retry {cid} (was {err}): {'ok' if parsed else err2}")
                    if parsed:
                        break


# --------------------------------------------------------------------------- features

V4_NUM = ["insight", "originality", "relevance", "writing", "novelty", "p_high", "p_low", "ordinal", "score"]


def cmd_features(args) -> None:
    recs = []
    for i, r in lj.read_raw(RAW_PATH).items():
        p = r.get("parsed")
        if not p:
            continue
        recs.append({"id": i, **{k: p[k] for k in ("insight", "originality", "relevance", "writing", "novelty", "p_high", "p_low")},
                     "ordinal": {"low": 0, "medium": 1, "high": 2}[p["overall"]],
                     "score": p["p_high"] - p["p_low"], "reason": p["reason"], "adds": p["adds"]})
    df = pd.DataFrame(recs)
    df.to_parquet(OUT_PATH, index=False)
    print(f"wrote {OUT_PATH} ({len(df)} rows, missing {len(common.load_items()) - len(df)})")


# --------------------------------------------------------------------------- evaluate


def cmd_evaluate(args) -> None:
    import combine
    import evaluate as ev
    from sklearn.metrics import roc_auc_score

    data, frames, cols, blocks = combine.load_data()
    v4 = pd.read_parquet(OUT_PATH).astype({"id": str})
    num = ["insight", "originality", "relevance", "writing", "p_high", "p_low"]
    data.X = data.X.merge(v4[["id"] + num + ["novelty", "score"]].rename(
        columns={c: f"V4__{c}" for c in num + ["novelty", "score"]}), on="id", how="left")
    cols["V4"] = [f"V4__{c}" for c in num]  # v1-shaped block from the v4 run (replacement for E)
    cols["NOV"] = ["V4__novelty"]
    cols["V4N"] = cols["V4"] + ["V4__novelty"]
    # run-to-run noise reference: v1 runs 2 and 3 in place of run 1
    for r_ in (2, 3):
        e = pd.read_parquet(common.FEATURES / f"E_llm_rubric_r{r_}.parquet").astype({"id": str})
        data.X = data.X.merge(e[["id"] + num].rename(columns={c: f"R{r_}__{c}" for c in num}), on="id", how="left")
        cols[f"R{r_}"] = [f"R{r_}__{c}" for c in num]
    data.cols = cols
    y = data.items["label"].to_numpy().astype(int)
    n_missing = int(data.X["V4__novelty"].isna().sum())
    print(f"v4 features missing for {n_missing} items")

    # ---- univariate
    v1 = pd.read_parquet(common.FEATURES / "E_llm_rubric.parquet").astype({"id": str}).set_index("id")
    X = data.X.set_index("id")
    uni = []
    feats = {"v4 score (p_high - p_low)": X["V4__score"], "v4 novelty": X["V4__novelty"],
             "v4 originality": X["V4__originality"], "v4 insight": X["V4__insight"], "v4 relevance": X["V4__relevance"],
             "v1 score (p_high - p_low)": v1["score"].reindex(X.index), "v1 originality": v1["originality"].reindex(X.index)}
    for name, v in feats.items():
        v = v.to_numpy(dtype=float)
        ok = ~np.isnan(v)
        ah, al = roc_auc_score(y[ok] == 2, v[ok]), roc_auc_score(y[ok] == 0, v[ok])
        uni.append({"feature": name, "n": int(ok.sum()), "auc_high": ah, "sign_high": "+" if ah > 0.5 else "-",
                    "auc_low": al, "sign_low": "+" if al > 0.5 else "-",
                    "mean_high": float(np.nanmean(v[y == 2])), "mean_med": float(np.nanmean(v[y == 1])),
                    "mean_low": float(np.nanmean(v[y == 0]))})
    uni = pd.DataFrame(uni)
    # novelty vs v1 / v4 sub-scores
    corr = pd.DataFrame({"novelty": X["V4__novelty"], "v4_originality": X["V4__originality"], "v4_insight": X["V4__insight"],
                         "v4_relevance": X["V4__relevance"], "v4_score": X["V4__score"],
                         "v1_score": v1["score"].reindex(X.index), "v1_originality": v1["originality"].reindex(X.index)}).corr("spearman")
    nov_dist = X["V4__novelty"].value_counts().sort_index().to_dict()
    nov_by_label = pd.crosstab(X["V4__novelty"], data.items.set_index("id")["label"].reindex(X.index)).to_dict()
    print(uni.round(3).to_string())
    print(corr.round(2).to_string())

    # ---- univariate scores through the three schemes (untrained: the score itself on every test fold)
    y_, groups, splits = ev.make_splits(data)
    short = data.items["short"].to_numpy().astype(bool)

    def fixed_score_summary(s):
        results = [(sc, f, te, s[te], {}) for sc, f, tr, te, ig in splits]
        summ = ev.summarise(y_, short, results)
        summ["selection_score"] = ev.selection_score(summ)
        return summ

    NovThreshold, NRow = nv.make_nov_threshold()
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    LLM_BLOCKS = {"E", "E3", "V4", "NOV", "V4N", "R2", "R3"}

    def make_pre(blocks, cols_, pca_k):
        """combine.make_preprocessor with the v4 blocks also treated as LLM blocks (median impute + indicator +
        standardise). Defined locally (not by patching combine.E_FILES) so joblib workers get it by value."""
        other = tuple(b for b in blocks if b not in LLM_BLOCKS)
        parts = list(ev.make_preprocessor(other, cols_, pca_k).transformers) if other else []
        for b in blocks:
            if b in LLM_BLOCKS:
                parts.append((b, Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                           ("sc", StandardScaler())]), cols_[b]))
        return ColumnTransformer(parts, sparse_threshold=0.0, verbose_feature_names_out=True)

    class LLMT(ev.TwoThreshold):
        def fit(self, X_, y_t):
            y_t = np.asarray(y_t)
            self.pre_ = make_pre(self.blocks, self.cols, self.pca_k).fit(X_)
            Z = self.pre_.transform(X_)
            self.m_med_ = self._clf().fit(Z, (y_t >= 1).astype(int))
            self.m_high_ = self._clf().fit(Z, (y_t == 2).astype(int))
            return self

    class Rel(NovThreshold):
        """LLMThreshold + in-fold relevance and novelty x relevance (novelty.py's NovThreshold, N_int = v4 novelty)."""

        def fit(self, X_, y_t):
            y_t = np.asarray(y_t)
            self.pre_ = make_pre(self.blocks, self.cols, self.pca_k).fit(X_)
            Z = self._Z(X_, y_t)
            self.m_med_ = self._clf().fit(Z, (y_t >= 1).astype(int))
            self.m_high_ = self._clf().fit(Z, (y_t == 2).astype(int))
            return self

    cols["N_int"] = ["V4__novelty"]

    from dataclasses import dataclass

    @dataclass
    class BRow(ev.Row):
        def make(self, cols_, params):
            return LLMT(blocks=self.blocks, cols=cols_, model=self.model, **params)

    @dataclass
    class RelRow(ev.Row):
        inter: str | None = None

        def make(self, cols_, params):
            return Rel(blocks=self.blocks, cols=cols_, model=self.model, inter=self.inter, **params)

    rows = [
        BRow("B+L", ("B", "L")),
        BRow("B+L+LLM(v1)", ("B", "L", "E")),
        BRow("B+L+LLM(v1 run 2) [noise ref]", ("B", "L", "R2")),
        BRow("B+L+LLM(v1 run 3) [noise ref]", ("B", "L", "R3")),
        BRow("B+L+LLM(v4)", ("B", "L", "V4")),
        BRow("B+L+LLM(v1)+nov", ("B", "L", "E", "NOV")),
        BRow("B+L+LLM(v4)+nov", ("B", "L", "V4N")),
        RelRow("B+L+LLM(v1)+nov×rel", ("B", "L", "E", "NOV"), inter="int"),
        BRow("v4 sub-scores + nov alone (LR)", ("V4N",)),
    ]
    res, oofs = {}, {}
    for name, s in [("v4 score alone (untrained)", X["V4__score"].to_numpy(dtype=float)),
                    ("v4 novelty alone (untrained)", X["V4__novelty"].to_numpy(dtype=float)),
                    ("v1 score alone (untrained)", v1["score"].reindex(X.index).to_numpy(dtype=float))]:
        res[name] = fixed_score_summary(np.nan_to_num(s, nan=np.nanmedian(s)))
        print(f"  {name:<32} sel={res[name]['selection_score']:.3f}")
    for r in rows:
        r.grid = ev.default_grid(r.blocks) if any(b in ev.EMB_FILES for b in r.blocks) else [{"C": c, "pca_k": None} for c in ev.C_GRID]
        s, o = ev.evaluate_row(r, data, args.n_jobs)
        res[r.name], oofs[r.name] = s, o
        safe = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9]+", "_", r.name)).strip("_")
        o.to_parquet(common.FEATURES / f"oof_nllm_{safe}.parquet", index=False)

    # ---- targeted check
    nine, extra = nv.derivative_ids()
    idx = pd.Index(data.items["id"].to_numpy())
    pct = {}
    for name in ["B+L+LLM(v1)", "B+L+LLM(v4)", "B+L+LLM(v1)+nov", "B+L+LLM(v1)+nov×rel"]:
        for sch in ["cv", "lso"]:
            pct[(name, sch)] = ev.oof_mean(oofs[name], sch).reindex(idx).rank(pct=True)
    v4i = v4.set_index("id")
    ctx = load_context()
    tc = []
    for i, title in {**nine, **extra}.items():
        r = {"id": i, "title": title[:55], "set": "9" if i in nine else "extra"}
        for (name, sch), p in pct.items():
            r[f"{name}|{sch}"] = float(p.get(i, np.nan))
        r["v1_score"] = float(v1.loc[i, "score"])
        r["v4_score"] = float(v4i.loc[i, "score"]) if i in v4i.index else np.nan
        r["novelty"] = int(v4i.loc[i, "novelty"]) if i in v4i.index else None
        r["adds"] = v4i.loc[i, "adds"] if i in v4i.index else ""
        r["nearest"] = ctx[i][0]["title"][:50] if ctx.get(i) else ""
        tc.append(r)
    tc = pd.DataFrame(tc)
    summ = {st: {c: float(tc.loc[tc["set"] == st, c].median()) for c in tc.columns if "|" in c} for st in ("9", "extra")}

    # correct highs: highs in B+L+LLM(v1)'s top quartile (CV); do they drop under v4 variants?
    base = pct[("B+L+LLM(v1)", "cv")]
    hi_ok = base[(y == 2) & (base.to_numpy() > 0.75)].index
    hi_check = {}
    for name in ["B+L+LLM(v4)", "B+L+LLM(v1)+nov", "B+L+LLM(v1)+nov×rel"]:
        p = pct[(name, "cv")]
        d = p.reindex(hi_ok) - base.reindex(hi_ok)
        hi_check[name] = {"n": int(len(hi_ok)), "still_top_quartile": int((p.reindex(hi_ok) > 0.75).sum()),
                          "median_pct_change": float(d.median()), "n_dropped_gt_10pts": int((d < -0.10).sum())}
    hi_nov = X.loc[hi_ok, "V4__novelty"].value_counts().sort_index().to_dict()
    all_lows_nov = X.loc[y == 0, "V4__novelty"].value_counts().sort_index().to_dict()
    lows_topq = {}
    for name in ["B+L+LLM(v1)", "B+L+LLM(v4)", "B+L+LLM(v1)+nov", "B+L+LLM(v1)+nov×rel"]:
        p = pct[(name, "cv")]
        lows_topq[name] = int((p[y == 0] > 0.75).sum())
    # biggest movers among correct highs (to see if novelty wrongly punishes good on-topic pieces)
    d = (pct[("B+L+LLM(v4)", "cv")].reindex(hi_ok) - base.reindex(hi_ok)).sort_values()
    hurt = [{"title": data.items.set_index("id").loc[i, "title"][:60], "base": float(base[i]),
             "v4": float(pct[("B+L+LLM(v4)", "cv")][i]), "novelty": int(v4i.loc[i, "novelty"]), "adds": v4i.loc[i, "adds"]}
            for i in d.index[:5]]
    hl_nov_low = X.loc[hi_ok][X.loc[hi_ok, "V4__novelty"] <= 2]
    hi_low_nov = [{"title": data.items.set_index("id").loc[i, "title"][:60], "novelty": int(v4i.loc[i, "novelty"]),
                   "adds": v4i.loc[i, "adds"]} for i in hl_nov_low.index[:8]]

    out = {"rows": res, "univariate": uni.to_dict("records"), "corr": corr.round(3).to_dict(),
           "novelty_distribution": nov_dist, "novelty_by_label": nov_by_label, "targeted": tc.to_dict("records"),
           "targeted_median_pct": summ, "correct_highs": hi_check, "correct_highs_novelty": hi_nov,
           "lows_novelty": all_lows_nov, "lows_in_top_quartile": lows_topq, "most_hurt_correct_highs": hurt,
           "correct_highs_with_novelty_le2": hi_low_nov, "n_missing": n_missing, "spend_total": lj.spent(),
           "experiment_spend": lj.spent() - START_TOTAL}
    (RESULTS / "novelty_llm_results.json").write_text(json.dumps(out, indent=2, default=str))

    order = list(res)
    md = ["# LLM novelty (v4): generated tables\n", ev.ablation_tables(res, order),
          "\n## Selection scores\n", "| Row | Selection | CV AUC-h | CV AUC-l | Time AUC-h | Time AUC-l | LSO AUC-h | LSO AUC-l |",
          "|---|---|---|---|---|---|---|---|"]
    for n in order:
        s = res[n]["all"]
        md.append(f"| {n} | {res[n]['selection_score']:.3f} | {s['cv']['auc_high']['mean']:.3f} | {s['cv']['auc_low']['mean']:.3f} | "
                  f"{s['time']['point']['auc_high']:.3f} | {s['time']['point']['auc_low']:.3f} | "
                  f"{s['lso']['auc_high']['mean']:.3f} | {s['lso']['auc_low']['mean']:.3f} |")
    md += ["\n## Univariate AUCs\n", ev.md_table(uni), "\n## Spearman correlations\n", ev.md_table(corr.round(2).reset_index()),
           f"\nNovelty distribution: `{nov_dist}`; by label (label -> novelty -> count): `{json.dumps(nov_by_label)}`\n",
           "\n## Targeted check\n", ev.md_table(tc.drop(columns=["adds"])),
           "\n" + "\n".join(f"- **{r['title']}** (novelty {r['novelty']}): {r['adds']}" for r in tc.to_dict("records")),
           f"\nMedians: `{json.dumps(summ)}`\n", f"\nCorrect highs: `{json.dumps(hi_check)}`; their novelty: `{hi_nov}`; lows' novelty: `{all_lows_nov}`\n",
           f"\nLows in top quartile (CV): `{json.dumps(lows_topq)}`\n",
           "\nMost hurt correct highs under B+L+LLM(v4):\n" + "\n".join(f"- {json.dumps(h)}" for h in hurt),
           "\nCorrect highs rated novelty <= 2:\n" + "\n".join(f"- {json.dumps(h)}" for h in hi_low_nov)]
    (RESULTS / "novelty_llm_tables.md").write_text("\n".join(md) + "\n")
    for n in order:
        s = res[n]["all"]
        print(f"{n:<34} sel={res[n]['selection_score']:.3f} cv={s['cv']['auc_high']['mean']:.3f}/{s['cv']['auc_low']['mean']:.3f} "
              f"time={s['time']['point']['auc_high']:.3f}/{s['time']['point']['auc_low']:.3f} "
              f"lso={s['lso']['auc_high']['mean']:.3f}/{s['lso']['auc_low']['mean']:.3f}")
    print(json.dumps({"targeted": summ, "correct_highs": hi_check, "lows_topq": lows_topq}, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("context")
    s = sub.add_parser("smoke")
    s.add_argument("--ids", nargs="*")
    r = sub.add_parser("run")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--ids-file")
    sub.add_parser("features")
    e = sub.add_parser("evaluate")
    e.add_argument("--n-jobs", type=int, default=14)
    args = ap.parse_args(argv)
    {"context": cmd_context, "smoke": cmd_smoke, "run": cmd_run, "features": cmd_features, "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
