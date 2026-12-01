"""Step 5: Claude reads the article and judges whether it is worth this reader's time.

Usage (all with `uv run python llm_judge.py ...`):
  smoke [--variant v1] [--n 10]     synchronous test on a few items (validates prompt + parsing + caching)
  profile                           one call: read ~60 train-fold articles with labels, write data/llm/taste_profile.md
  run --variant v --run r [--set items|later]   submit a Message Batch, wait, collect, retry failures
  features                          write features/E_llm_<variant>[_rN].parquet and E_llm_best_avg.parquet
  evaluate [--best v]               test-fold metrics with bootstrap CIs, plus the metadata baseline (set A)
  spend                             print the spend ledger

Model and prices (from the claude-api skill, cached 2026-11-03):
  claude-sonnet-5-5: $2.00 / MTok input, $10.00 / MTok output, cache read $0.10 (0.05x),
  cache write 1.25x (5 min TTL) or 2x (1 h TTL). Batch API halves every token price.
  Sonnet 5.5 rejects non-default temperature, so sampling stays at the default (1.0); runs differ.
  Thinking is turned off with thinking={"type": "between_tools"} (the only way on Sonnet 5.5),
  because thinking tokens bill as output and would roughly double the cost per item.

Cost arithmetic (written before running, assuming ~4 chars per token; the smoke test measured ~2.8, so
truncation limits were converted at 2.8 chars/token and the token counts below hold):
  per item, uncached: article <=3,000 tok (mean ~2,300 after truncation) + ~250 tok metadata/instructions
  per item, cached prefix: v1 ~900 tok, v2 ~11,000 tok (12 examples x ~800), v3 ~2,500 tok
  output ~150 tok (JSON, no thinking)
  one batch run over 997 items, batch prices ($1 in, $5 out, $0.05 cache read, $2 1h-write per MTok):
    uncached input 997 x 2,550 = 2.5M tok  -> $2.55
    output         997 x   150 = 0.15M tok -> $0.75
    prefix reads   v1 0.9M -> $0.05 ; v2 11M -> $0.55 ; v3 2.5M -> $0.12  (if batch cache hits)
    prefix worst case, no cache hits at all: v2 11M at $1 -> $11  (v1 $0.9, v3 $2.5)
  => v1 ~$3.4, v2 ~$3.9 (up to ~$14 with no cache hits), v3 ~$3.5, profile call ~$0.2,
     2 extra runs of the best variant ~$7-8, later.parquet (684 items, longer) ~$2.5, smoke ~$0.5.
  Expected total ~$21; the HARD budget is $25. Every submit is pre-checked against a conservative
  estimate (no cache hits) and refused if it could cross the budget; actual spend comes from the
  usage fields of every response and is logged to data/llm/spend.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import DATA, FEATURES, SEED, load_items, time_split

LLM = DATA / "llm"
RAW = LLM / "raw"
SPEND_FILE = LLM / "spend.json"
SPLIT_FILE = LLM / "prompt_inputs.json"
PROFILE_FILE = LLM / "taste_profile.md"
BATCHES_FILE = LLM / "batches.json"

MODEL = "claude-sonnet-5-5"
PRICE = {"in": 2.00, "out": 10.00, "cache_read": 0.10, "cw5": 2.50, "cw1h": 4.00}  # $/MTok, standard
BUDGET = 25.0
CHARS_PER_TOKEN = 2.8  # calibrated by the smoke test: Sonnet 5.5 averaged ~2.8 chars/token on long articles
ARTICLE_TOKENS = 3000
EXAMPLE_TOKENS = 800
PROFILE_ITEM_TOKENS = 600
VARIANTS = ("v1", "v2", "v3")
VARIANT_NAMES = {"v1": "rubric", "v2": "examples", "v3": "profile"}
LABELS = {0: "low", 1: "medium", 2: "high"}

# --------------------------------------------------------------------------- spend ledger


def load_spend() -> dict:
    if SPEND_FILE.exists():
        return json.loads(SPEND_FILE.read_text())
    return {"budget_usd": BUDGET, "model": MODEL, "prices_per_mtok": PRICE, "total_usd": 0.0, "entries": []}


def usage_cost(usage: dict, batch: bool) -> tuple[float, dict]:
    cc = usage.get("cache_creation") or {}
    cw5 = cc.get("ephemeral_5m_input_tokens")
    cw1h = cc.get("ephemeral_1h_input_tokens")
    total_cw = usage.get("cache_creation_input_tokens") or 0
    if cw5 is None and cw1h is None:  # unknown split: assume the dearer 1h write
        cw5, cw1h = 0, total_cw
    cw5, cw1h = cw5 or 0, cw1h or 0
    toks = {
        "in": usage.get("input_tokens") or 0,
        "out": usage.get("output_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "cw5": cw5,
        "cw1h": cw1h,
    }
    cost = sum(toks[k] * PRICE[k] for k in toks) / 1e6
    return cost * (0.5 if batch else 1.0), toks


def record_spend(label: str, usages: list[dict], batch: bool) -> float:
    ledger = load_spend()
    tot_cost, tot = 0.0, {"in": 0, "out": 0, "cache_read": 0, "cw5": 0, "cw1h": 0}
    for u in usages:
        c, t = usage_cost(u, batch)
        tot_cost += c
        for k in tot:
            tot[k] += t[k]
    ledger["entries"].append({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label, "model": MODEL, "batch": batch, "n_responses": len(usages),
        "tokens": tot, "cost_usd": round(tot_cost, 4),
    })
    ledger["total_usd"] = round(sum(e["cost_usd"] for e in ledger["entries"]), 4)
    LLM.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.write_text(json.dumps(ledger, indent=2))
    print(f"[spend] {label}: ${tot_cost:.3f} ({len(usages)} responses, {tot}) -> total ${ledger['total_usd']:.2f}")
    return tot_cost


def spent() -> float:
    return load_spend()["total_usd"]


def check_budget(estimate: float, what: str) -> None:
    s = spent()
    if s + estimate > BUDGET:
        sys.exit(f"[budget] refusing {what}: spent ${s:.2f} + estimate ${estimate:.2f} > ${BUDGET:.2f}")
    print(f"[budget] {what}: spent ${s:.2f}, conservative estimate ${estimate:.2f}, cap ${BUDGET:.2f}")


# --------------------------------------------------------------------------- text helpers


def truncate(text: str, tokens: int) -> tuple[str, bool]:
    text = (text or "").strip()
    limit = int(tokens * CHARS_PER_TOKEN)
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    # end on a paragraph or sentence boundary when one is reasonably close
    for sep in ("\n\n", ". ", "\n"):
        i = cut.rfind(sep)
        if i > limit * 0.8:
            cut = cut[: i + len(sep)]
            break
    return cut.rstrip(), True


def fmt_meta(row: pd.Series) -> str:
    def s(v):
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()

    wc = row.get("word_count")
    wc = int(wc) if pd.notna(wc) else int(row.get("n_words") or 0)
    lines = [
        f"Title: {s(row.get('title')) or '(none)'}",
        f"Site: {s(row.get('site_name')) or '(unknown)'}",
        f"Author: {s(row.get('author')) or '(unknown)'}",
        f"Format: {s(row.get('category')) or '(unknown)'}",
        f"Length: {wc:,} words",
    ]
    return "\n".join(lines)


def fmt_article(row: pd.Series, tokens: int) -> str:
    body, cut = truncate(row.get("text") or "", tokens)
    if not body:
        body = "(no body text was extracted; judge from the metadata)"
    note = "\n[... article truncated here ...]" if cut else ""
    return f"{fmt_meta(row)}\n\n<text>\n{body}{note}\n</text>"


# --------------------------------------------------------------------------- prompts

RUBRIC = """You help one reader triage their reading queue. They save far more articles than they can ever read (newsletters, essays, trade news, blog posts, the odd email, tweet or video page), and want to know which ones deserve their limited reading time.

Your job: read one saved item and predict how this reader will rate it after reading it in full. The reader's rating is a single gut judgement of whether the item was "worth my time overall". It blends three things:
- relevance to what they care about,
- insight: did it change how they think, teach them something non-obvious, or give them a usable idea,
- writing: is it clear, dense, well argued, a pleasure to read rather than padded, promotional or rehashed.
It is not a pure quality score and not a pure topic score.

The reader's three ratings:
- high: clearly worth the time; they would recommend it or come back to it.
- medium: fine, mildly useful or interesting, but forgettable. This is the default; most items land here (roughly 60%).
- low: not worth the time: thin, generic, promotional, recycled news, clickbait, or irrelevant to them.
Roughly a quarter of items end up high and a sixth low.

You see the metadata a person sees in their reader app (title, site, author, format, length) and the start of the text (long items are cut off; judge the whole from what you see).

Answer with JSON only, in this order:
- reason: one sentence explaining the judgement.
- insight, originality, relevance, writing: integers 1-5 (1 = very poor, 3 = average for things people save, 5 = exceptional). relevance is relevance to this reader as far as you can tell.
- overall: "low", "medium" or "high", your single best guess of the reader's rating.
- p_high, p_low: integers 0-100, your calibrated probability (in percent) that the reader rated it high, and that they rated it low. Use the base rates above as your starting point and move away from them only as far as the evidence warrants. p_high + p_low must not exceed 100."""

EXAMPLES_INTRO = """
Below are {n} items this reader has already read and rated, so you can calibrate to their taste. Each shows what you would see for a new item plus the reader's rating. The texts are cut shorter here than for the item you will judge."""

PROFILE_INTRO = """
Below is a profile of this reader's taste, written by an analyst who read a sample of articles the reader had already rated. Use it to judge relevance and to predict their rating.

<taste_profile>
{profile}
</taste_profile>"""

USER_TMPL = """Judge this item for the reader.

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
        "overall": {"type": "string", "enum": ["low", "medium", "high"]},
        "p_high": {"type": "integer"},
        "p_low": {"type": "integer"},
    },
    "required": ["reason", "insight", "originality", "relevance", "writing", "overall", "p_high", "p_low"],
    "additionalProperties": False,
}

PROFILE_PROMPT = """Below are {n} articles one reader saved, read in full, and then rated as high, medium or low. Their rating is a single gut judgement of whether the article was "worth my time overall": a blend of relevance to their interests, insight, and writing quality. Medium is the default; high means clearly worth it; low means not worth the time. Each article shows the metadata the reader saw (title, site, author, format, length), the start of the text, and the rating.

{articles}

Write a one-page profile (about 500-700 words) of this reader's taste that another model could use to predict their rating of a new article from its metadata and opening text. Cover:
1. The topics and questions they care about most, and those they don't care about.
2. What separates high from medium for them: kinds of insight, argument, depth, voice, formats and lengths.
3. What makes something low: the red flags.
4. Sources, authors or genres that tend to land high or low, stated as tendencies rather than rules (a new article from an unfamiliar source should still be judgeable).
5. Any surprises: things you'd expect them to like that they rate low, or vice versa.
Be concrete and specific to this reader, not generic advice about good writing. Write in plain prose with short headed sections. Output only the profile."""


def prompt_inputs(items: pd.DataFrame) -> dict:
    """Fixed choice of example and profile items, drawn from the train fold only."""
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())
    train, _ = time_split(items)
    tr = items[train]
    rng = random.Random(SEED)

    def pick(pool: pd.DataFrame, per_class: int, exclude: set) -> list[str]:
        out = []
        for lab in (2, 1, 0):
            ids = sorted(pool.loc[(pool["label"] == lab) & ~pool["id"].isin(exclude), "id"].tolist())
            out += rng.sample(ids, per_class)
        return out

    long_enough = tr[~tr["short"].astype(bool)]
    examples = pick(long_enough, 4, set())
    profile = pick(long_enough, 20, set(examples))
    rng.shuffle(examples)
    rng.shuffle(profile)
    d = {"examples": examples, "profile": profile}
    LLM.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(d, indent=2))
    return d


def system_blocks(variant: str, items: pd.DataFrame) -> list[dict]:
    text = RUBRIC
    if variant == "v2":
        ex_ids = prompt_inputs(items)["examples"]
        ex = items.set_index("id").loc[ex_ids].reset_index()
        parts = [EXAMPLES_INTRO.format(n=len(ex))]
        for i, row in ex.iterrows():
            parts.append(f"\n<example index=\"{i + 1}\">\n{fmt_article(row, EXAMPLE_TOKENS)}\n"
                         f"Reader's rating: {LABELS[int(row['label'])]}\n</example>")
        text += "\n" + "\n".join(parts)
    elif variant == "v3":
        if not PROFILE_FILE.exists():
            sys.exit("taste profile missing; run `profile` first")
        text += "\n" + PROFILE_INTRO.format(profile=PROFILE_FILE.read_text().strip())
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral", "ttl": "1h"}}]


def request_params(variant: str, row: pd.Series, system: list[dict]) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 700,
        "system": system,
        "thinking": {"type": "between_tools"},
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": USER_TMPL.format(article=fmt_article(row, ARTICLE_TOKENS))}],
    }


def estimate_cost(params_list: list[dict], batch: bool, out_tokens: int = 250) -> float:
    """Conservative: 2.4 chars/token, no cache hits at all, output at out_tokens."""
    chars = sum(len(p["system"][0]["text"]) + len(p["messages"][0]["content"]) for p in params_list)
    tin = chars / 2.4
    tout = out_tokens * len(params_list)
    cost = (tin * PRICE["in"] + tout * PRICE["out"]) / 1e6
    return cost * (0.5 if batch else 1.0)


# --------------------------------------------------------------------------- parsing


def parse_message(msg: dict) -> tuple[dict | None, str]:
    """Return (parsed, error)."""
    if msg.get("stop_reason") == "refusal":
        return None, f"refusal:{(msg.get('stop_details') or {}).get('category')}"
    texts = [b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text"]
    raw = "".join(texts).strip()
    if not raw:
        return None, f"empty:{msg.get('stop_reason')}"
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None, "nojson"
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None, "badjson"
    try:
        out = {k: int(d[k]) for k in ("insight", "originality", "relevance", "writing")}
        out["overall"] = str(d["overall"]).lower()
        out["p_high"] = float(np.clip(float(d["p_high"]), 0, 100))
        out["p_low"] = float(np.clip(float(d["p_low"]), 0, 100))
        out["reason"] = str(d.get("reason", ""))
    except (KeyError, TypeError, ValueError) as e:
        return None, f"fields:{e}"
    if out["overall"] not in ("low", "medium", "high"):
        return None, "overall"
    return out, ""


# --------------------------------------------------------------------------- data sets


def load_set(name: str) -> pd.DataFrame:
    if name == "items":
        return load_items()
    return pd.read_parquet(DATA / f"{name}.parquet")


def raw_path(variant: str, run: int, set_name: str):
    suffix = "" if set_name == "items" else f"_{set_name}"
    return RAW / f"{variant}_r{run}{suffix}.jsonl"


def read_raw(path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[r["id"]] = r  # later lines (retries) override earlier ones
    return out


# --------------------------------------------------------------------------- commands


def client():
    import anthropic

    return anthropic.Anthropic(max_retries=4)


def sync_call(cl, params: dict, label: str) -> dict:
    msg = cl.messages.create(**params).to_dict()
    record_spend(label, [msg.get("usage") or {}], batch=False)
    return msg


def cmd_smoke(args):
    items = load_items()
    train, test = time_split(items)
    rng = np.random.default_rng(SEED)
    # a mix: classes, a short item, train and test
    picks = []
    for lab in (0, 1, 2):
        pool = items[(items["label"] == lab) & ~items["short"].astype(bool)]["id"].tolist()
        picks += list(rng.choice(pool, 3, replace=False))
    shorts = items[items["short"].astype(bool)]["id"].tolist()
    if shorts:
        picks.append(rng.choice(shorts))
    picks = picks[: args.n]
    sub = items.set_index("id").loc[picks].reset_index()
    system = system_blocks(args.variant, items)
    plist = [request_params(args.variant, r, system) for _, r in sub.iterrows()]
    check_budget(estimate_cost(plist, batch=False), f"smoke {args.variant} x{len(plist)}")
    cl = client()
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"smoke_{args.variant}.jsonl"
    with out.open("a") as f:
        for (_, row), p in zip(sub.iterrows(), plist):
            msg = sync_call(cl, p, f"smoke {args.variant}")
            parsed, err = parse_message(msg)
            u = msg.get("usage") or {}
            chars = len(p["system"][0]["text"]) + len(p["messages"][0]["content"])
            tin = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
            print(f"{row['id']} label={LABELS[int(row['label'])]:6s} short={bool(row['short'])} "
                  f"in={u.get('input_tokens')} cr={u.get('cache_read_input_tokens')} cw={u.get('cache_creation_input_tokens')} "
                  f"out={u.get('output_tokens')} chars/tok={chars / max(tin, 1):.2f} stop={msg.get('stop_reason')} err={err}")
            print("   ", json.dumps(parsed)[:400] if parsed else msg.get("content"))
            f.write(json.dumps({"id": row["id"], "variant": args.variant, "message": msg, "error": err}) + "\n")


def cmd_profile(args):
    items = load_items()
    ids = prompt_inputs(items)["profile"]
    sub = items.set_index("id").loc[ids].reset_index()
    arts = []
    for i, row in sub.iterrows():
        arts.append(f"<article index=\"{i + 1}\">\n{fmt_article(row, PROFILE_ITEM_TOKENS)}\n"
                    f"Reader's rating: {LABELS[int(row['label'])]}\n</article>")
    prompt = PROFILE_PROMPT.format(n=len(sub), articles="\n\n".join(arts))
    est = (len(prompt) / 2.4 * PRICE["in"] + 8000 * PRICE["out"]) / 1e6
    check_budget(est, "taste profile")
    cl = client()
    params = {
        "model": MODEL, "max_tokens": 16000,
        "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": prompt}],
    }
    msg = sync_call(cl, params, "taste profile")
    text = "".join(b.get("text", "") for b in msg["content"] if b.get("type") == "text").strip()
    if msg.get("stop_reason") != "end_turn" or not text:
        sys.exit(f"profile call ended with {msg.get('stop_reason')}")
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "taste_profile_response.json").write_text(json.dumps({"message": msg, "item_ids": ids}, indent=2))
    PROFILE_FILE.write_text(text + "\n")
    print(text)


def observed_cost_per_item(variant: str, set_name: str) -> float | None:
    suffix = "" if set_name == "items" else f"_{set_name}"
    pat = re.compile(rf"^batch {variant}_r\d+{suffix} ")
    es = [e for e in load_spend()["entries"] if pat.match(e["label"]) and e["n_responses"] >= 50]
    if not es:
        return None
    return max(e["cost_usd"] / e["n_responses"] for e in es)


def save_batches(key: str, entry: dict):
    # rewrite only this run's entry, so parallel runs of different variants don't clobber each other
    disk = json.loads(BATCHES_FILE.read_text()) if BATCHES_FILE.exists() else {}
    disk[key] = entry
    BATCHES_FILE.write_text(json.dumps(disk, indent=2))


def cmd_run(args):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    df = load_set(args.set)
    if args.limit:
        df = df.head(args.limit)
    path = raw_path(args.variant, args.run, args.set)
    RAW.mkdir(parents=True, exist_ok=True)
    done = {k for k, v in read_raw(path).items() if v.get("parsed")}
    todo = df[~df["id"].isin(done)]
    key = path.stem
    batches = json.loads(BATCHES_FILE.read_text()) if BATCHES_FILE.exists() else {}
    cl = client()
    system = system_blocks(args.variant, load_items())
    rows = {r["id"]: r for _, r in todo.iterrows()}
    params = {i: request_params(args.variant, r, system) for i, r in rows.items()}

    bid = batches.get(key, {}).get("pending")
    if bid is None and params:
        est = estimate_cost(list(params.values()), batch=True)
        obs = observed_cost_per_item(args.variant, args.set)
        if obs is not None:  # an earlier batch of this variant tells us the real cost (cache behaviour included)
            est = min(est, obs * len(params) * 1.25)
        check_budget(est, f"batch {key} x{len(params)}")
        reqs = [Request(custom_id=i, params=MessageCreateParamsNonStreaming(**p)) for i, p in params.items()]
        b = cl.messages.batches.create(requests=reqs)
        bid = b.id
        batches.setdefault(key, {"history": []})
        batches[key]["pending"] = bid
        batches[key]["history"].append(bid)
        save_batches(key, batches[key])
        print(f"submitted {bid} with {len(reqs)} requests")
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
    with path.open("a") as f:
        for res in cl.messages.batches.results(bid):
            r = res.to_dict()
            cid = r["custom_id"]
            if r["result"]["type"] == "succeeded":
                msg = r["result"]["message"]
                usages.append(msg.get("usage") or {})
                parsed, err = parse_message(msg)
                f.write(json.dumps({"id": cid, "variant": args.variant, "run": args.run, "batch": bid,
                                    "message": msg, "parsed": parsed, "error": err}) + "\n")
                if parsed:
                    n_ok += 1
                else:
                    failed.append((cid, err))
            else:
                failed.append((cid, r["result"]["type"]))
                f.write(json.dumps({"id": cid, "variant": args.variant, "run": args.run, "batch": bid,
                                    "result": r["result"], "parsed": None, "error": r["result"]["type"]}) + "\n")
    record_spend(f"batch {key} {bid}", usages, batch=True)
    batches[key]["pending"] = None
    save_batches(key, batches[key])
    print(f"collected {n_ok} parsed, {len(failed)} failed: {failed[:10]}")
    # retry failures synchronously (up to 2 attempts each)
    if failed:
        check_budget(estimate_cost([params[c] for c, _ in failed if c in params], batch=False) * 2, "retries")
        with path.open("a") as f:
            for cid, err in failed:
                if cid not in params:
                    continue
                for attempt in range(2):
                    try:
                        msg = sync_call(cl, params[cid], f"retry {key}")
                    except Exception as e:  # noqa: BLE001 - log and move on
                        print(f"retry {cid} failed: {e!r}")
                        continue
                    parsed, err2 = parse_message(msg)
                    f.write(json.dumps({"id": cid, "variant": args.variant, "run": args.run, "batch": "sync-retry",
                                        "message": msg, "parsed": parsed, "error": err2, "first_error": err}) + "\n")
                    print(f"retry {cid} (was {err}): {'ok' if parsed else err2}")
                    if parsed:
                        break


# --------------------------------------------------------------------------- features

NUM_COLS = ["insight", "originality", "relevance", "writing", "p_high", "p_low", "ordinal", "score"]


def frame_from_raw(path) -> pd.DataFrame:
    recs = []
    for i, r in read_raw(path).items():
        p = r.get("parsed")
        if not p:
            continue
        recs.append({"id": i, **{k: p[k] for k in ("insight", "originality", "relevance", "writing", "p_high", "p_low")},
                     "ordinal": {"low": 0, "medium": 1, "high": 2}[p["overall"]],
                     "score": p["p_high"] - p["p_low"], "reason": p["reason"]})
    return pd.DataFrame(recs)


def contaminated_ids(variant: str, items: pd.DataFrame) -> set:
    pi = prompt_inputs(items)
    return set(pi["examples"]) if variant == "v2" else set(pi["profile"]) if variant == "v3" else set()


def write_variant_features(variant: str, items: pd.DataFrame) -> list[pd.DataFrame]:
    runs = []
    for run in (1, 2, 3):
        p = raw_path(variant, run, "items")
        if not p.exists():
            continue
        df = frame_from_raw(p)
        df["prompt_input"] = df["id"].isin(contaminated_ids(variant, items))
        name = f"E_llm_{VARIANT_NAMES[variant]}" + ("" if run == 1 else f"_r{run}")
        df.to_parquet(FEATURES / f"{name}.parquet", index=False)
        print(f"wrote features/{name}.parquet ({len(df)} rows, missing {len(items) - len(df)})")
        runs.append(df)
    return runs


def average_runs(runs: list[pd.DataFrame]) -> pd.DataFrame:
    cat = pd.concat(runs)
    avg = cat.groupby("id")[NUM_COLS].mean()
    avg["n_runs"] = cat.groupby("id").size()
    avg["prompt_input"] = cat.groupby("id")["prompt_input"].any()
    return avg.reset_index()


def cmd_features(args):
    items = load_items()
    FEATURES.mkdir(exist_ok=True)
    allruns = {v: write_variant_features(v, items) for v in VARIANTS}
    best = args.best or best_variant()
    if best and len(allruns.get(best, [])) >= 1:
        avg = average_runs(allruns[best])
        avg["variant"] = VARIANT_NAMES[best]
        avg.to_parquet(FEATURES / "E_llm_best_avg.parquet", index=False)
        print(f"wrote features/E_llm_best_avg.parquet from {len(allruns[best])} runs of {best}")
        later = raw_path(best, 1, "later")
        if later.exists():
            df = frame_from_raw(later)
            df["variant"] = VARIANT_NAMES[best]
            df.to_parquet(FEATURES / "E_llm_later.parquet", index=False)
            print(f"wrote features/E_llm_later.parquet ({len(df)} rows)")


# --------------------------------------------------------------------------- evaluation


def quarter_share(s: np.ndarray, hit: np.ndarray, q: int) -> float:
    """Share of the q highest-scored items that are hits, with ties at the cut-off shared out
    fractionally (the expectation under random tie-breaking), so coarse scores are handled fairly."""
    thr = np.sort(s)[::-1][q - 1]
    above, at = s > thr, s == thr
    w = (q - above.sum()) / at.sum()
    return float((hit[above].sum() + w * hit[at].sum()) / q)


def metrics(y: np.ndarray, s: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    n = len(y)
    q = max(1, int(round(n / 4)))
    return {
        "auc_high": roc_auc_score(y == 2, s) if 0 < (y == 2).sum() < n else np.nan,
        "auc_low": roc_auc_score(y == 0, -s) if 0 < (y == 0).sum() < n else np.nan,
        "spearman": spearmanr(y, s).statistic,
        "high_top_q": quarter_share(s, y == 2, q),
        "low_bottom_q": quarter_share(-s, y == 0, q),
    }


def boot(y: np.ndarray, s: np.ndarray, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(SEED)
    point = metrics(y, s)
    samples = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        m = metrics(y[idx], s[idx])
        for k in m:
            samples[k].append(m[k])
    return {k: (point[k], np.nanpercentile(samples[k], 2.5), np.nanpercentile(samples[k], 97.5)) for k in point}


def meta_baseline_scores(items: pd.DataFrame, train: np.ndarray) -> np.ndarray:
    """PLAN set A: binary tokens for site, author, word-count band, category, source (min count 3 on train),
    two balanced logistic regressions (>=medium, high), score = sum of probabilities."""
    from sklearn.linear_model import LogisticRegression

    wc = items["word_count"].fillna(items["n_words"]).fillna(0)
    band = pd.cut(wc, [-1, 299, 799, 1499, 2999, 5999, np.inf],
                  labels=["<300", "300-800", "800-1500", "1500-3000", "3000-6000", ">6000"]).astype(str)
    toks = pd.DataFrame({
        "site": "site=" + items["site_name"].fillna("").str.strip().str.lower(),
        "author": "author=" + items["author"].fillna("").str.strip().str.lower(),
        "band": "band=" + band,
        "cat": "cat=" + items["category"].fillna(""),
        "src": "src=" + items["source"].fillna(""),
    })
    counts = pd.Series(toks[train].values.ravel()).value_counts()
    vocab = [t for t, c in counts.items() if c >= 3 and not t.endswith("=")]
    idx = {t: j for j, t in enumerate(vocab)}
    X = np.zeros((len(items), len(vocab)))
    for i, row in enumerate(toks.values):
        for t in row:
            if t in idx:
                X[i, idx[t]] = 1
    y = items["label"].to_numpy()
    s = np.zeros(len(items))
    for target in (y >= 1, y == 2):
        m = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit(X[train], target[train])
        s += m.predict_proba(X)[:, 1]
    return s


def fmt_row(name: str, n: int, b: dict) -> str:
    cells = [f"{b[k][0]:.3f} [{b[k][1]:.2f}, {b[k][2]:.2f}]" if k.startswith(("auc", "spear"))
             else f"{b[k][0]:.0%} [{b[k][1]:.0%}, {b[k][2]:.0%}]" for k in
             ("auc_high", "auc_low", "spearman", "high_top_q", "low_bottom_q")]
    return f"| {name} | {n} | " + " | ".join(cells) + " |"


HEADER = ("| Scorer | n | AUC high | AUC low | Spearman | High in top quarter | Low in bottom quarter |\n"
          "|---|---|---|---|---|---|---|")


def load_variant_runs(variant: str) -> list[pd.DataFrame]:
    out = []
    for run in (1, 2, 3):
        name = f"E_llm_{VARIANT_NAMES[variant]}" + ("" if run == 1 else f"_r{run}")
        p = FEATURES / f"{name}.parquet"
        if p.exists():
            out.append(pd.read_parquet(p))
    return out


def best_variant() -> str | None:
    p = LLM / "eval.json"
    if p.exists():
        return json.loads(p.read_text()).get("best")
    return None


def cmd_evaluate(args):
    items = load_items().reset_index(drop=True)
    train, test = time_split(items)
    y = items["label"].to_numpy()
    lines = [f"Test fold: newest 25% by label date, n={test.sum()} "
             f"(high {np.mean(y[test] == 2):.0%}, low {np.mean(y[test] == 0):.0%}). 95% bootstrap CIs, 1,000 resamples.",
             "Note: label_at is a stand-in (the archive date), because the score tags were rewritten on 2026-11-29; "
             "the time split orders items by when they were archived, not when they were scored.",
             "", HEADER]
    summary = {}
    meta = meta_baseline_scores(items, train)
    lines.append(fmt_row("Metadata baseline (set A, logistic, train fold)", int(test.sum()), boot(y[test], meta[test])))
    for v in VARIANTS:
        runs = load_variant_runs(v)
        if not runs:
            continue
        for label, df in [("run 1", runs[0])] + ([(f"avg of {len(runs)} runs", average_runs(runs))] if len(runs) > 1 else []):
            m = items[["id", "label"]].merge(df, on="id", how="left")
            mask = test & m["score"].notna().to_numpy()
            b = boot(y[mask], m["score"].to_numpy()[mask])
            lines.append(fmt_row(f"LLM {v} {VARIANT_NAMES[v]} ({label})", int(mask.sum()), b))
            if label == "run 1":
                summary[v] = (b["auc_high"][0] + b["auc_low"][0]) / 2
            # ordinal-only score as a check
            if label == "run 1":
                bo = boot(y[mask], m["ordinal"].to_numpy()[mask].astype(float))
                lines.append(fmt_row(f"  {v} overall label only (ordinal)", int(mask.sum()), bo))
    lines += ["", "Test fold excluding short items (<150 words):", "", HEADER]
    short = items["short"].astype(bool).to_numpy()
    tl = test & ~short
    lines.append(fmt_row("Metadata baseline", int(tl.sum()), boot(y[tl], meta[tl])))
    for v in VARIANTS:
        runs = load_variant_runs(v)
        if not runs:
            continue
        df = average_runs(runs) if len(runs) > 1 else runs[0]
        m = items[["id"]].merge(df, on="id", how="left")
        mask = tl & m["score"].notna().to_numpy()
        lines.append(fmt_row(f"LLM {v} {VARIANT_NAMES[v]}", int(mask.sum()), boot(y[mask], m["score"].to_numpy()[mask])))
    lines += ["", "Train fold (contaminated prompt-input items excluded per variant):", "", HEADER]
    lines.append(fmt_row("Metadata baseline (in-sample, optimistic)", int(train.sum()), boot(y[train], meta[train])))
    for v in VARIANTS:
        runs = load_variant_runs(v)
        if not runs:
            continue
        m = items[["id"]].merge(runs[0], on="id", how="left")
        excl = items["id"].isin(contaminated_ids(v, items)).to_numpy()
        mask = train & ~excl & m["score"].notna().to_numpy()
        lines.append(fmt_row(f"LLM {v} {VARIANT_NAMES[v]} run 1 (excl. {excl.sum()} prompt inputs)", int(mask.sum()),
                             boot(y[mask], m["score"].to_numpy()[mask])))
    best = max(summary, key=summary.get) if summary else None
    if best:
        lines += ["", f"Best variant by test-fold mean(AUC high, AUC low) of run 1: {best} ({VARIANT_NAMES[best]}), "
                      f"{summary[best]:.3f}. Chosen on the test fold, so a mild selection effect applies.",
                  "Scores: " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items())]
    # parse problems
    probs = []
    for p in sorted(RAW.glob("v*_r*.jsonl")):
        recs = [json.loads(line) for line in p.read_text().splitlines()]
        errs = [r["error"] for r in recs if r.get("error")]
        final_missing = sum(1 for r in read_raw(p).values() if not r.get("parsed"))
        probs.append(f"{p.name}: {len(errs)} failed responses before retry ({sorted(set(errs))}), {final_missing} unresolved")
    lines += ["", "Parsing / refusals:"] + probs
    lines += ["", f"Spend so far: ${spent():.2f} of ${BUDGET:.0f}"]
    text = "\n".join(lines)
    print(text)
    (LLM / "eval.md").write_text(text + "\n")
    (LLM / "eval.json").write_text(json.dumps({"best": best, "mean_auc_run1": summary}, indent=2))


def cmd_spend(args):
    led = load_spend()
    for e in led["entries"]:
        print(f"{e['ts']} {e['label']:40s} ${e['cost_usd']:.3f}")
    print(f"total ${led['total_usd']:.2f} of ${BUDGET}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke"); s.add_argument("--variant", default="v1", choices=VARIANTS); s.add_argument("--n", type=int, default=10)
    sub.add_parser("profile")
    r = sub.add_parser("run"); r.add_argument("--variant", required=True, choices=VARIANTS); r.add_argument("--run", type=int, default=1)
    r.add_argument("--set", default="items", choices=["items", "later"]); r.add_argument("--limit", type=int, default=0)
    f = sub.add_parser("features"); f.add_argument("--best", choices=VARIANTS)
    sub.add_parser("evaluate")
    sub.add_parser("spend")
    args = ap.parse_args()
    {"smoke": cmd_smoke, "profile": cmd_profile, "run": cmd_run, "features": cmd_features,
     "evaluate": cmd_evaluate, "spend": cmd_spend}[args.cmd](args)


if __name__ == "__main__":
    main()
