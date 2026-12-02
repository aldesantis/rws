"""The three jobs: train a scorer on your rated documents, score the rest, and tag them in Reader."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import documents as docs_mod
from .embed import Embedder, EmbeddingCache
from .judge import Judge, SpendLedger
from .model import FALLBACK, FULL, LABELS, ScorerBundle, base_rates, check_labels, design_matrix, fit_variant
from .readwise import ReadwiseClient
from .settings import DEFAULT_PREDICTION_PREFIX, Paths

Log = Callable[[str], None]


@dataclass
class Context:
    paths: Paths
    client: ReadwiseClient
    log: Log = print
    embedder: Embedder | None = None

    def embeddings(self) -> EmbeddingCache:
        if self.embedder is None:
            self.embedder = Embedder(log=self.log)
        return EmbeddingCache(self.paths.embeddings, self.embedder)

    def judge(self, rates: dict[str, float], client=None) -> Judge:
        return Judge(self.paths.judgements, rates, SpendLedger(self.paths.spend), client=client, log=self.log)


# ---------------------------------------------------------------------- fetching


def fetch_labelled(ctx: Context, label_tags: dict[str, str], refresh: bool) -> pd.DataFrame:
    """Every document carrying exactly one of the label tags, with its text and `label` (0, 1, 2)."""
    tag_to_label = {label_tags[name]: i for i, name in enumerate(LABELS)}
    found: list[dict] = []
    for tag in tag_to_label:
        ctx.log(f"Fetching documents tagged {tag}")
        found += ctx.client.list_documents({"tag": tag, "withHtmlContent": "true"}, f"tag_{tag}", refresh)
    found = [d for d in docs_mod.dedupe(found) if docs_mod.is_document(d)]
    labelled, labels, conflicts = [], [], 0
    for d in found:
        hits = {tag_to_label[t] for t in docs_mod.tag_names(d) if t in tag_to_label}
        if len(hits) == 1:
            labelled.append(d)
            labels.append(hits.pop())
        elif len(hits) > 1:
            conflicts += 1
    if conflicts:
        ctx.log(f"  skipped {conflicts} documents with more than one rating tag")
    df = docs_mod.to_frame(labelled)
    df["label"] = np.asarray(labels, dtype="int64")
    return df


def fetch_locations(ctx: Context, locations: list[str], refresh: bool, html: bool = True) -> list[dict]:
    """Every document in the given Reader locations (new, later, shortlist, archive, feed)."""
    out: list[dict] = []
    for loc in locations:
        params = {"location": loc}
        if html:
            params["withHtmlContent"] = "true"
        ctx.log(f"Fetching {loc}{'' if html else ' (tags only)'}")
        out += ctx.client.list_documents(params, f"location_{loc}" if html else f"location_{loc}_tags", refresh)
    return [d for d in docs_mod.dedupe(out) if docs_mod.is_document(d)]


# ---------------------------------------------------------------------- training


def train(
    ctx: Context,
    label_tags: dict[str, str],
    use_llm: bool,
    max_spend: float,
    refresh: bool = True,
    anthropic_client=None,
) -> ScorerBundle:
    items = fetch_labelled(ctx, label_tags, refresh)
    y = items["label"].to_numpy()
    counts = np.bincount(y, minlength=3)
    ctx.log(f"{len(items)} rated documents: " + ", ".join(f"{counts[i]} {LABELS[i]}" for i in range(3)))
    check_labels(y)
    rates = base_rates(y)

    emb = ctx.embeddings().get(items)
    judgements = ctx.judge(rates, anthropic_client).judge(items, max_spend) if use_llm else None

    ctx.log("Fitting and cross-validating")
    X = design_matrix(items, emb, judgements)
    bundle = ScorerBundle(
        label_tags=dict(label_tags),
        base_rates=rates,
        embed_model=ctx.embeddings().embedder.spec.model_id,
        fallback=fit_variant(X, y, FALLBACK, rates),
        n_labels=len(items),
    )
    if judgements is not None:
        judged = X[[f"E__{c}" for c in ("p_high", "p_low")]].notna().all(axis=1).to_numpy()
        if judged.sum() < len(X):
            ctx.log(f"  {len(X) - judged.sum()} rated documents have no judgement; the imputer fills them in")
        bundle.full = fit_variant(X, y, FULL, rates)
    bundle.save(ctx.paths.model)
    return bundle


# ---------------------------------------------------------------------- scoring


def score(
    ctx: Context,
    bundle: ScorerBundle,
    locations: list[str],
    use_llm: bool,
    max_spend: float,
    refresh: bool = True,
    anthropic_client=None,
    prefix: str = DEFAULT_PREDICTION_PREFIX,
    rescore: bool = False,
) -> pd.DataFrame:
    """Score every document in `locations` that has no rating tag. Writes and returns the predictions.

    Documents that already carry a `<prefix><band>` tag are skipped unless `rescore` is set.
    """
    label_set = set(bundle.label_tags.values())
    found = [d for d in fetch_locations(ctx, locations, refresh) if not set(docs_mod.tag_names(d)) & label_set]
    if not rescore:
        ours = set(prediction_tags(prefix).values())
        unscored = [d for d in found if not set(docs_mod.tag_names(d)) & ours]
        if len(unscored) < len(found):
            ctx.log(f"  skipped {len(found) - len(unscored)} documents that already have a prediction tag (--rescore)")
        found = unscored
    ctx.log(f"{len(found)} unrated documents")
    lib = docs_mod.to_frame(found)
    columns = ["id", "title", "site_name", "location", "url", "score", "band", "model", "reason"]
    if lib.empty:
        return pd.DataFrame(columns=columns)

    emb = ctx.embeddings().get(lib)
    use_llm = use_llm and bundle.full is not None
    judgements = ctx.judge(bundle.base_rates, anthropic_client).judge(lib, max_spend) if use_llm else None
    X = design_matrix(lib, emb, judgements)
    pred = lib[["id", "title", "site_name", "location", "url"]].merge(bundle.predict(X), on="id")
    if judgements is not None:
        pred = pred.merge(judgements[["id", "reason"]], on="id", how="left")
    else:
        pred["reason"] = None
    pred = pred[columns].sort_values("score", ascending=False).reset_index(drop=True)
    pred["score"] = pred["score"].round(4)
    ctx.paths.root.mkdir(parents=True, exist_ok=True)
    pred.to_csv(ctx.paths.predictions, index=False)
    return pred


# ---------------------------------------------------------------------- tagging


def prediction_tags(prefix: str) -> dict[int, str]:
    return {i: f"{prefix}{name}" for i, name in enumerate(LABELS)}


def plan_tag_updates(
    predictions: pd.DataFrame,
    current_tags: dict[str, list[str]],
    label_tags: set[str],
    prefix: str,
) -> list[dict]:
    """The bulk updates that give each predicted document exactly one `<prefix><band>` tag.

    Other tags are kept. Documents that disappeared, or were rated by hand since they were
    scored, are left alone, as are documents whose tags are already right.
    """
    names = prediction_tags(prefix)
    ours = set(names.values())
    updates = []
    for doc_id, band in zip(predictions["id"], predictions["band"], strict=False):
        tags = current_tags.get(str(doc_id))
        if tags is None or set(tags) & label_tags:
            continue
        new = [t for t in tags if t not in ours] + [names[int(band)]]
        if sorted(new) != sorted(tags):
            updates.append({"id": str(doc_id), "tags": new})
    return updates


def current_tags(ctx: Context, locations: list[str]) -> dict[str, list[str]]:
    """Each document's tags right now (a quick listing without HTML)."""
    return {str(d["id"]): docs_mod.tag_names(d) for d in fetch_locations(ctx, locations, refresh=True, html=False)}
