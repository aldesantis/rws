"""Claude's rubric judgement of each document (feature block E).

Claude reads the metadata and the first ~3,000 tokens of a document and returns insight,
originality, relevance and writing (1-5), its best guess of your rating, and its
probabilities that you rate it high or low. The six numbers are model features; the
one-sentence reason travels with the score as its explanation.

The prompt contains no labelled examples, only your label base rates (rounded to 5%), so the
judgements never leak training labels. Requests go through the Message Batches API (half
price), with the system prompt cached. Results are stored by prompt and document id, so a
document is judged once per prompt. Every response's cost is written to a spend ledger, and
each run refuses to start if its conservative estimate exceeds the run's spending cap.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "claude-sonnet-5-5"
# USD per million tokens, standard (non-batch) prices. Batch requests cost half.
PRICES = {"in": 2.00, "out": 10.00, "cache_read": 0.10, "cw5": 2.50, "cw1h": 4.00}
CHARS_PER_TOKEN = 2.8  # measured on long English articles
ARTICLE_TOKENS = 3000
MAX_OUTPUT_TOKENS = 700
NUMERIC_FIELDS = ["insight", "originality", "relevance", "writing", "p_high", "p_low"]

RUBRIC = """You help one reader triage their reading queue. They save far more articles than they can ever read (newsletters, essays, trade news, blog posts, the odd email, tweet or video page), and want to know which ones deserve their limited reading time.

Your job: read one saved item and predict how this reader will rate it after reading it in full. The reader's rating is a single gut judgement of whether the item was "worth my time overall". It blends three things:
- relevance to what they care about,
- insight: did it change how they think, teach them something non-obvious, or give them a usable idea,
- writing: is it clear, dense, well argued, a pleasure to read rather than padded, promotional or rehashed.
It is not a pure quality score and not a pure topic score.

The reader's three ratings:
- high: clearly worth the time; they would recommend it or come back to it.
- medium: fine, mildly useful or interesting, but forgettable. This is the default; most items land here (roughly {medium}%).
- low: not worth the time: thin, generic, promotional, recycled news, clickbait, or irrelevant to them.
Roughly {high}% of items end up high and {low}% low.

You see the metadata a person sees in their reader app (title, site, author, format, length) and the start of the text (long items are cut off; judge the whole from what you see).

Answer with JSON only, in this order:
- reason: one sentence explaining the judgement.
- insight, originality, relevance, writing: integers 1-5 (1 = very poor, 3 = average for things people save, 5 = exceptional). relevance is relevance to this reader as far as you can tell.
- overall: "low", "medium" or "high", your single best guess of the reader's rating.
- p_high, p_low: integers 0-100, your calibrated probability (in percent) that the reader rated it high, and that they rated it low. Use the base rates above as your starting point and move away from them only as far as the evidence warrants. p_high + p_low must not exceed 100."""

USER_TEMPLATE = """Judge this item for the reader.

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


class BudgetExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------------- prompts


def rounded_rates(base_rates: dict[str, float]) -> dict[str, int]:
    """Base rates as whole percentages rounded to 5, so small label changes keep the prompt (and cache)."""
    return {k: int(5 * round(100 * base_rates[k] / 5)) for k in ("low", "medium", "high")}


def system_prompt(base_rates: dict[str, float]) -> str:
    return RUBRIC.format(**rounded_rates(base_rates))


def truncate(text: str, tokens: int) -> tuple[str, bool]:
    """Cut text to about `tokens` tokens, ending on a paragraph or sentence when one is close."""
    text = (text or "").strip()
    limit = int(tokens * CHARS_PER_TOKEN)
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    for sep in ("\n\n", ". ", "\n"):
        i = cut.rfind(sep)
        if i > limit * 0.8:
            cut = cut[: i + len(sep)]
            break
    return cut.rstrip(), True


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA else str(v).strip()


def format_article(row: pd.Series, tokens: int = ARTICLE_TOKENS) -> str:
    wc = row.get("word_count")
    wc = int(wc) if pd.notna(wc) else int(row.get("n_words") or 0)
    meta = "\n".join(
        [
            f"Title: {_s(row.get('title')) or '(none)'}",
            f"Site: {_s(row.get('site_name')) or '(unknown)'}",
            f"Author: {_s(row.get('author')) or '(unknown)'}",
            f"Format: {_s(row.get('category')) or '(unknown)'}",
            f"Length: {wc:,} words",
        ]
    )
    body, cut = truncate(row.get("text") or "", tokens)
    if not body:
        body = "(no body text was extracted; judge from the metadata)"
    note = "\n[... article truncated here ...]" if cut else ""
    return f"{meta}\n\n<text>\n{body}{note}\n</text>"


def request_params(system: str, row: pd.Series) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "thinking": {"type": "between_tools"},  # no thinking before the answer
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": USER_TEMPLATE.format(article=format_article(row))}],
    }


def estimate_cost(params: list[dict], batch: bool, out_tokens: int = 250) -> float:
    """Conservative: 2.4 characters a token, no cache hits, `out_tokens` of output each."""
    chars = sum(len(p["system"][0]["text"]) + len(p["messages"][0]["content"]) for p in params)
    cost = (chars / 2.4 * PRICES["in"] + out_tokens * len(params) * PRICES["out"]) / 1e6
    return cost * (0.5 if batch else 1.0)


# ---------------------------------------------------------------------- parsing


def parse_message(msg: dict) -> tuple[dict | None, str]:
    """(judgement, "") or (None, error) from a Messages API response as a dict."""
    if msg.get("stop_reason") == "refusal":
        return None, "refusal"
    raw = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text").strip()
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


# ---------------------------------------------------------------------- spend


def usage_cost(usage: dict, batch: bool) -> float:
    cc = usage.get("cache_creation") or {}
    cw5, cw1h = cc.get("ephemeral_5m_input_tokens"), cc.get("ephemeral_1h_input_tokens")
    if cw5 is None and cw1h is None:  # unknown split: assume the dearer 1-hour write
        cw5, cw1h = 0, usage.get("cache_creation_input_tokens") or 0
    tokens = {
        "in": usage.get("input_tokens") or 0,
        "out": usage.get("output_tokens") or 0,
        "cache_read": usage.get("cache_read_input_tokens") or 0,
        "cw5": cw5 or 0,
        "cw1h": cw1h or 0,
    }
    cost = sum(tokens[k] * PRICES[k] for k in tokens) / 1e6
    return cost * (0.5 if batch else 1.0)


class SpendLedger:
    """Every API call's cost, appended to a JSON file."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {"total_usd": 0.0, "entries": []}

    @property
    def total(self) -> float:
        return float(self.load()["total_usd"])

    def record(self, label: str, usages: list[dict], batch: bool) -> float:
        cost = sum(usage_cost(u, batch) for u in usages)
        ledger = self.load()
        ledger["entries"].append(
            {
                "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                "label": label,
                "model": MODEL,
                "batch": batch,
                "n_responses": len(usages),
                "cost_usd": round(cost, 4),
            }
        )
        ledger["total_usd"] = round(sum(e["cost_usd"] for e in ledger["entries"]), 4)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(ledger, indent=2))
        return cost


# ---------------------------------------------------------------------- judging


def anthropic_client():
    import anthropic

    return anthropic.Anthropic(max_retries=4)


class Judge:
    """Judgements for documents, stored in `<directory>/<prompt-hash>.jsonl`."""

    def __init__(
        self,
        directory: Path,
        base_rates: dict[str, float],
        ledger: SpendLedger,
        client=None,
        poll_seconds: float = 60,
        log: Callable[[str], None] = print,
    ):
        self.system = system_prompt(base_rates)
        self.prompt_id = hashlib.sha256(f"{MODEL}\n{self.system}".encode()).hexdigest()[:12]
        self.directory = directory
        self.path = directory / f"{self.prompt_id}.jsonl"
        self.batches_path = directory / "pending_batches.json"
        self.ledger = ledger
        self._client = client
        self.poll_seconds = poll_seconds
        self._log = log

    @property
    def client(self):
        if self._client is None:
            self._client = anthropic_client()
        return self._client

    def stored(self) -> pd.DataFrame:
        """Every stored judgement: id, the six numbers, reason."""
        recs = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                if r.get("judgement"):
                    recs[r["id"]] = {"id": r["id"], **r["judgement"]}
        cols = ["id", *NUMERIC_FIELDS, "reason"]
        return pd.DataFrame(list(recs.values()), columns=[*cols, "overall"])[cols]

    def _append(self, records: list[dict]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def _pending(self) -> str | None:
        if self.batches_path.exists():
            return json.loads(self.batches_path.read_text()).get(self.prompt_id)
        return None

    def _set_pending(self, batch_id: str | None) -> None:
        d = json.loads(self.batches_path.read_text()) if self.batches_path.exists() else {}
        if batch_id:
            d[self.prompt_id] = batch_id
        else:
            d.pop(self.prompt_id, None)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.batches_path.write_text(json.dumps(d, indent=2))

    def judge(self, df: pd.DataFrame, max_spend: float) -> pd.DataFrame:
        """Judgements for every row of df, submitting one batch for those not stored yet.

        Raises BudgetExceeded, before sending anything, if the estimate exceeds `max_spend`.
        Documents Claude fails on twice are left out of the result.
        """

        def missing() -> dict[str, dict]:
            known = set(self.stored()["id"])
            todo = df[~df["id"].astype(str).isin(known)].drop_duplicates("id")
            return {str(r["id"]): request_params(self.system, r) for _, r in todo.iterrows()}

        pending = self._pending()
        if pending:  # a batch from an interrupted run: collect it before submitting anything new
            self._log(f"Collecting batch {pending} from an earlier run")
            params = missing()
            self._retry([c for c in self._collect(pending) if c in params], params)
        params = missing()
        if params:
            estimate = estimate_cost(list(params.values()), batch=True)
            if estimate > max_spend:
                raise BudgetExceeded(
                    f"judging {len(params)} documents could cost up to ${estimate:.2f}, "
                    f"over the ${max_spend:.2f} cap (raise --max-spend or use --no-llm)"
                )
            self._log(f"Judging {len(params)} documents with {MODEL} (Batch API, at most about ${estimate:.2f})")
            self._retry([c for c in self._collect(self._submit(params)) if c in params], params)
        have = self.stored()
        return have[have["id"].isin(set(df["id"].astype(str)))].reset_index(drop=True)

    def _submit(self, params: dict[str, dict]) -> str:
        requests = [{"custom_id": cid, "params": p} for cid, p in params.items()]
        batch = self.client.messages.batches.create(requests=requests)
        self._set_pending(batch.id)
        return batch.id

    def _collect(self, batch_id: str) -> list[str]:
        while True:
            b = self.client.messages.batches.retrieve(batch_id)
            if b.processing_status == "ended":
                break
            rc = b.request_counts
            self._log(f"  batch {batch_id}: {rc.processing} processing, {rc.succeeded} done, {rc.errored} errored")
            time.sleep(self.poll_seconds)
        usages, records, failed = [], [], []
        for res in self.client.messages.batches.results(batch_id):
            r = res.to_dict()
            cid = r["custom_id"]
            if r["result"]["type"] == "succeeded":
                msg = r["result"]["message"]
                usages.append(msg.get("usage") or {})
                judgement, error = parse_message(msg)
            else:
                judgement, error = None, r["result"]["type"]
            records.append({"id": cid, "judgement": judgement, "error": error})
            if judgement is None:
                failed.append(cid)
        self._append(records)
        cost = self.ledger.record(f"batch {batch_id}", usages, batch=True)
        self._set_pending(None)
        self._log(f"  {len(records) - len(failed)} judged, {len(failed)} failed, ${cost:.2f}")
        return failed

    def _retry(self, ids: list[str], params: dict[str, dict]) -> None:
        for cid in ids:
            for _ in range(2):
                try:
                    msg = self.client.messages.create(**params[cid]).to_dict()
                except Exception as e:  # noqa: BLE001 - one document's failure shouldn't stop the run
                    self._log(f"  retry of {cid} failed: {e!r}")
                    continue
                self.ledger.record(f"retry {cid}", [msg.get("usage") or {}], batch=False)
                judgement, error = parse_message(msg)
                self._append([{"id": cid, "judgement": judgement, "error": error}])
                if judgement:
                    break
