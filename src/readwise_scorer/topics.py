"""Suggest topic tags (`topic-*` by default) for documents that have none, from the topics you already use.

By default Claude picks one to three of your existing topics, guided by up to eight titles you
filed under each. With `--no-llm`, one balanced logistic regression per topic is trained on the
bge-m3 embeddings of every topic-tagged document in your archive instead, and its
cross-validated quality is printed before it predicts anything.
"""

from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import documents as docs_mod
from .judge import BudgetExceeded, SpendLedger, anthropic_client, format_article
from .pipeline import Context, fetch_locations

MODEL = "claude-sonnet-5-5"
MAX_TOPICS = 3
EXAMPLES_PER_TOPIC = 8
ARTICLE_TOKENS = 1500
COST_PER_DOCUMENT = 0.006  # conservative: measured about $0.003
MIN_POSITIVES = 10  # the classifier skips rarer topics
SEED = 20261129


def topic_names(doc: dict, prefix: str) -> list[str]:
    return [t for t in docs_mod.tag_names(doc) if t.startswith(prefix)]


# ---------------------------------------------------------------------- Claude


def system_prompt(tagged: list[dict], topics: list[str], prefix: str) -> str:
    """Seeded, so the prompt (and the cache keyed on it) is stable for the same library."""
    rng = random.Random(SEED)
    parts = []
    for t in topics:
        titles = sorted({d["title"] for d in tagged if t in topic_names(d, prefix) and d.get("title")})
        rng.shuffle(titles)
        parts.append(f"{t}:\n" + "\n".join(f"  - {s}" for s in titles[:EXAMPLES_PER_TOPIC]))
    return (
        "You tag articles in a reader's Readwise library with topic tags. Use only these tags, "
        "as the reader uses them (example titles the reader filed under each):\n\n"
        + "\n\n".join(parts)
        + f"\n\nGive 1 to {MAX_TOPICS} tags per article, the fewest that fit. Most articles get 1 or 2."
    )


def claude_topics(
    lib: pd.DataFrame,
    tagged: list[dict],
    topics: list[str],
    prefix: str,
    cache_path: Path,
    ledger: SpendLedger,
    max_spend: float,
    client=None,
    log=print,
) -> dict[str, list[str]]:
    system = system_prompt(tagged, topics, prefix)
    key = hashlib.sha256(f"{MODEL}\n{system}".encode()).hexdigest()[:12]
    cache: dict[str, list[str]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            if r["prompt"] == key:
                cache[r["id"]] = r["tags"]
    todo = lib[~lib["id"].isin(cache)]
    if len(todo):
        estimate = len(todo) * COST_PER_DOCUMENT
        if estimate > max_spend:
            raise BudgetExceeded(
                f"tagging {len(todo)} documents could cost up to ${estimate:.2f}, over the ${max_spend:.2f} cap"
            )
        log(f"Tagging {len(todo)} documents with {MODEL} (at most about ${estimate:.2f})")
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["tags"],
            "properties": {"tags": {"type": "array", "items": {"type": "string", "enum": topics}}},
        }
        cl = client or anthropic_client()

        def call(row: pd.Series) -> tuple[str, list[str] | None, dict]:
            msg = cl.messages.create(
                model=MODEL,
                max_tokens=300,
                thinking={"type": "between_tools"},
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": format_article(row, ARTICLE_TOKENS)}],
            )
            usage = msg.usage.to_dict()
            if msg.stop_reason != "end_turn":
                log(f"  {row['id']}: stopped with {msg.stop_reason}, left untagged")
                return row["id"], None, usage
            text = next(b.text for b in msg.content if b.type == "text")
            tags = [t for t in dict.fromkeys(json.loads(text)["tags"]) if t in topics][:MAX_TOPICS]
            return row["id"], tags or None, usage

        rows = [r for _, r in todo.iterrows()]
        results = [call(rows[0])]  # writes the prompt cache before the parallel calls
        with ThreadPoolExecutor(8) as pool:
            results += list(pool.map(call, rows[1:]))
        ledger.record(f"topic tags ({len(results)} documents)", [u for _, _, u in results], batch=False)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a") as f:
            for doc_id, tags, _ in results:
                if tags:
                    f.write(json.dumps({"id": doc_id, "prompt": key, "tags": tags}) + "\n")
                    cache[doc_id] = tags
    return {i: cache[i] for i in lib["id"] if i in cache}


# ---------------------------------------------------------------------- classifier


def _topic_model():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        PCA(64, random_state=SEED),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000),
    )


def topic_probabilities(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """One regression per topic; NaN columns for topics with fewer than MIN_POSITIVES examples."""
    P = np.full((len(Xte), Ytr.shape[1]), np.nan)
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].sum() >= MIN_POSITIVES:
            P[:, j] = _topic_model().fit(Xtr, Ytr[:, j]).predict_proba(Xte)[:, 1]
    return P


def decide(P: np.ndarray, threshold: float) -> np.ndarray:
    """Topics at or above the threshold, always the most likely one, at most MAX_TOPICS."""
    P = np.nan_to_num(P, nan=-1.0)
    out = (threshold <= P).astype(int)
    order = np.argsort(-P, axis=1)
    rows = np.arange(len(P))
    out[rows, order[:, 0]] = 1
    for k in range(MAX_TOPICS, P.shape[1]):
        out[rows, order[:, k]] = 0
    return out


def choose_threshold(X: np.ndarray, Y: np.ndarray, topics: list[str], log=print) -> float:
    """5-fold cross-validation: log the quality and return the threshold with the best micro F1."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import KFold

    P = np.full(Y.shape, np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        P[te] = topic_probabilities(X[tr], Y[tr], X[te])
    grid = np.round(np.arange(0.5, 0.96, 0.05), 2)
    f1s = [f1_score(Y, decide(P, t), average="micro") for t in grid]
    best = float(grid[int(np.argmax(f1s))])
    D = decide(P, best)
    log(f"  cross-validated micro F1 {max(f1s):.3f} at threshold {best}, {D.sum(1).mean():.2f} topics per document")
    rare = [t for j, t in enumerate(topics) if np.isnan(P[:, j]).all()]
    if rare:
        log(f"  never predicted (fewer than {MIN_POSITIVES} examples): {', '.join(rare)}")
    return best


def classifier_topics(ctx: Context, lib: pd.DataFrame, prefix: str, refresh: bool) -> dict[str, list[str]]:
    archive = fetch_locations(ctx, ["archive"], refresh=refresh, html=False)
    topics = sorted({t for d in archive for t in topic_names(d, prefix)})
    if not topics:
        raise ValueError(f"no archived document has a {prefix}* tag to learn from")
    found: list[dict] = []
    for t in topics:
        found += ctx.client.list_documents({"tag": t, "withHtmlContent": "true"}, f"tag_{t}", refresh)
    found = [d for d in docs_mod.dedupe(found) if docs_mod.is_document(d)]
    train = docs_mod.to_frame(found)
    train_topics = [topic_names(d, prefix) for d in found]
    emb = ctx.embeddings().get(pd.concat([train, lib], ignore_index=True)).set_index("id")
    X = emb.loc[train["id"]].to_numpy()
    Y = np.array([[t in ts for t in topics] for ts in train_topics], dtype=int)
    ctx.log(f"Cross-validating on {len(train)} documents and {len(topics)} topics")
    threshold = choose_threshold(X, Y, topics, ctx.log)
    D = decide(topic_probabilities(X, Y, emb.loc[lib["id"]].to_numpy()), threshold)
    return {i: [t for t, on in zip(topics, row, strict=False) if on] for i, row in zip(lib["id"], D, strict=False)}


# ---------------------------------------------------------------------- entry point


def suggest(
    ctx: Context,
    locations: list[str],
    prefix: str,
    use_llm: bool,
    max_spend: float,
    refresh: bool = True,
    anthropic_client=None,
) -> pd.DataFrame:
    """Topic suggestions for documents in `locations` with no `prefix` tag. Writes and returns them."""
    found = [d for d in fetch_locations(ctx, locations, refresh) if not topic_names(d, prefix)]
    ctx.log(f"{len(found)} documents without a {prefix}* tag")
    columns = ["id", "title", "site_name", "location", "url", "topics"]
    if not found:
        return pd.DataFrame(columns=columns)
    lib = docs_mod.to_frame(found)
    if use_llm:
        tagged = [d for d in fetch_locations(ctx, ["archive"], refresh, html=False) if topic_names(d, prefix)]
        topics = sorted({t for d in tagged for t in topic_names(d, prefix)})
        if not topics:
            raise ValueError(f"no archived document has a {prefix}* tag to learn from")
        tags = claude_topics(
            lib,
            tagged,
            topics,
            prefix,
            ctx.paths.topics / "claude.jsonl",
            SpendLedger(ctx.paths.spend),
            max_spend,
            client=anthropic_client,
            log=ctx.log,
        )
    else:
        tags = classifier_topics(ctx, lib, prefix, refresh)
    pred = lib[["id", "title", "site_name", "location", "url"]].copy()
    pred["topics"] = pred["id"].map(tags)
    pred = pred.dropna(subset=["topics"])
    pred = pred[pred["topics"].map(len) > 0].reset_index(drop=True)
    ctx.paths.root.mkdir(parents=True, exist_ok=True)
    pred.assign(topics=pred["topics"].str.join(" ")).to_csv(ctx.paths.topic_predictions, index=False)
    return pred[columns]


def plan_topic_updates(pred: pd.DataFrame, current: dict[str, list[str]], prefix: str) -> list[dict]:
    """Add the suggested topics to documents that still have no `prefix` tag; keep every other tag."""
    updates = []
    for doc_id, topics in zip(pred["id"], pred["topics"], strict=False):
        tags = current.get(str(doc_id))
        if tags is None or any(t.startswith(prefix) for t in tags):
            continue
        updates.append({"id": str(doc_id), "tags": tags + list(topics)})
    return updates
