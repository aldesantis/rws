"""Shared fakes: no test touches the network, Readwise, Claude or a real embedding model."""

from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from readwise_scorer.embed import EmbedSpec


class WhitespaceTokenizer:
    """Mimics a fast tokenizer's offset mapping, one token per whitespace-separated word."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True, verbose=False):
        return {"offset_mapping": [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]}


class FakeEmbedder:
    """Deterministic 16-dim vectors; documents whose text says 'great' point one way, 'bad' the other."""

    spec = EmbedSpec(model_id="fake/model")

    def __init__(self):
        self.calls = 0
        self._log = lambda *_: None

    def embed(self, df: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        rows = []
        for doc_id, text in zip(df["id"], df["text"], strict=False):
            seed = int(hashlib.sha256(str(doc_id).encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=16)
            v[0] += 3.0 * ("great" in text) - 3.0 * ("bad" in text)
            rows.append(v / np.linalg.norm(v))
        out = pd.DataFrame(np.array(rows, dtype=np.float32), columns=[f"e{i}" for i in range(16)])
        out.insert(0, "id", [str(i) for i in df["id"]])
        return out


def make_doc(doc_id: str, text: str, tags=(), location="archive", category="article", **kw) -> dict:
    return {
        "id": doc_id,
        "url": f"https://example.com/{doc_id}",
        "title": f"Title {doc_id}",
        "author": "Someone",
        "site_name": "Example",
        "category": category,
        "location": location,
        "word_count": len(text.split()),
        "saved_at": "2026-01-01T00:00:00Z",
        "html_content": f"<p>{text}</p>",
        "tags": {t: {"name": t} for t in tags},
        **kw,
    }


def rated_library(n_per_label: int = 20) -> list[dict]:
    docs = []
    words = {"score-low": "bad", "score-medium": "plain", "score-high": "great"}
    for tag, word in words.items():
        for i in range(n_per_label):
            text = " ".join([word] * (5 + i % 7) + ["filler"] * (40 + 13 * i))
            docs.append(make_doc(f"{tag}-{i}", text, tags=[tag]))
    return docs


class FakeReadwise:
    """Answers list_documents from an in-memory library and records set_tags calls."""

    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.updates: list[dict] = []

    def list_documents(self, params, cache_key=None, refresh=False):
        out = self.docs
        if "tag" in params:
            out = [d for d in out if params["tag"] in d["tags"]]
        if "location" in params:
            out = [d for d in out if d["location"] == params["location"]]
        if params.get("withHtmlContent") != "true":
            out = [{k: v for k, v in d.items() if k != "html_content"} for d in out]
        return out

    def set_tags(self, updates):
        self.updates += list(updates)


class FakeAnthropic:
    """Batch and sync Messages API stand-in that judges by the words in the article."""

    def __init__(self):
        self.submitted: list[list[dict]] = []
        self._results: dict[str, list] = {}
        self.messages = SimpleNamespace(
            batches=SimpleNamespace(create=self._create, retrieve=self._retrieve, results=self._get_results),
            create=self._sync,
        )

    @staticmethod
    def _message(content: str) -> dict:
        p_high = 70 if "great" in content else 10
        p_low = 70 if "bad" in content else 10
        body = {
            "reason": "fake",
            "insight": 3,
            "originality": 3,
            "relevance": 3,
            "writing": 3,
            "overall": "medium",
            "p_high": p_high,
            "p_low": p_low,
        }
        return {
            "content": [{"type": "text", "text": json.dumps(body)}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        }

    def _create(self, requests):
        self.submitted.append(requests)
        bid = f"batch_{len(self.submitted)}"
        self._results[bid] = [
            SimpleNamespace(
                to_dict=lambda r=r: {
                    "custom_id": r["custom_id"],
                    "result": {"type": "succeeded", "message": self._message(r["params"]["messages"][0]["content"])},
                }
            )
            for r in requests
        ]
        return SimpleNamespace(id=bid)

    def _retrieve(self, bid):
        return SimpleNamespace(processing_status="ended")

    def _get_results(self, bid):
        return self._results[bid]

    def _sync(self, **params):
        msg = self._message(params["messages"][0]["content"])
        return SimpleNamespace(to_dict=lambda: msg)


@pytest.fixture
def tokenizer():
    return WhitespaceTokenizer()
