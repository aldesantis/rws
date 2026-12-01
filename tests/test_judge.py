import json

import pandas as pd
import pytest

from readwise_scorer import judge as j

from .conftest import FakeAnthropic

RATES = {"low": 0.16, "medium": 0.60, "high": 0.24}


def test_system_prompt_rounds_base_rates():
    text = j.system_prompt(RATES)
    assert "(roughly 60%)" in text and "Roughly 25% of items end up high and 15% low." in text
    assert j.system_prompt({"low": 0.161, "medium": 0.6, "high": 0.239}) == text


def test_truncate_prefers_paragraph_boundary():
    text = "a" * 2500 + "\n\n" + "b" * 2000  # limit is 2,800 characters; the break is within 20%
    cut, was_cut = j.truncate(text, 1000)
    assert was_cut and cut == "a" * 2500
    assert j.truncate("short", 1000) == ("short", False)


def test_format_article_handles_missing_values():
    row = pd.Series(
        {
            "title": "T",
            "site_name": None,
            "author": float("nan"),
            "category": "article",
            "word_count": pd.NA,
            "n_words": 1234,
            "text": "",
        }
    )
    out = j.format_article(row)
    assert "Site: (unknown)" in out and "Author: (unknown)" in out and "Length: 1,234 words" in out
    assert "no body text was extracted" in out


@pytest.mark.parametrize(
    "text,error",
    [("", "empty:end_turn"), ("nope", "nojson"), ('{"insight": 1}', "fields:'originality'")],
)
def test_parse_message_errors(text, error):
    msg = {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}
    assert j.parse_message(msg) == (None, error)


def test_parse_message_clips_and_extracts_json():
    body = {
        "reason": "r",
        "insight": 5,
        "originality": 4,
        "relevance": 3,
        "writing": 2,
        "overall": "HIGH",
        "p_high": 140,
        "p_low": -3,
    }
    msg = {"content": [{"type": "text", "text": "sure: " + json.dumps(body)}]}
    out, err = j.parse_message(msg)
    assert err == "" and out["overall"] == "high" and out["p_high"] == 100 and out["p_low"] == 0
    assert j.parse_message({"stop_reason": "refusal"}) == (None, "refusal")


def test_usage_cost_halves_for_batches():
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert j.usage_cost(usage, batch=False) == pytest.approx(3.0)
    assert j.usage_cost(usage, batch=True) == pytest.approx(1.5)


def _docs(n):
    return pd.DataFrame(
        {
            "id": [f"d{i}" for i in range(n)],
            "title": "t",
            "site_name": "s",
            "author": "a",
            "category": "article",
            "word_count": 10,
            "n_words": 10,
            "text": ["great stuff" if i % 2 else "bad stuff" for i in range(n)],
        }
    )


def test_judge_batches_once_and_caches(tmp_path):
    client = FakeAnthropic()
    ledger = j.SpendLedger(tmp_path / "spend.json")
    judge = j.Judge(tmp_path, RATES, ledger, client=client, poll_seconds=0, log=lambda *_: None)
    first = judge.judge(_docs(4), max_spend=5)
    second = judge.judge(_docs(4), max_spend=5)
    assert len(client.submitted) == 1 and len(client.submitted[0]) == 4
    assert first.equals(second)
    assert set(first.columns) == {"id", *j.NUMERIC_FIELDS, "reason"}
    assert first.set_index("id").loc["d1", "p_high"] == 70
    assert ledger.total > 0


def test_judge_refuses_over_budget(tmp_path):
    client = FakeAnthropic()
    judge = j.Judge(tmp_path, RATES, j.SpendLedger(tmp_path / "s.json"), client=client, log=lambda *_: None)
    with pytest.raises(j.BudgetExceeded):
        judge.judge(_docs(10), max_spend=0.0001)
    assert client.submitted == []


def test_judge_collects_an_interrupted_batch_then_submits_the_rest(tmp_path):
    client = FakeAnthropic()
    judge = j.Judge(tmp_path, RATES, j.SpendLedger(tmp_path / "s.json"), client=client, log=lambda *_: None)
    docs = _docs(4)
    judge._submit({str(r["id"]): j.request_params(judge.system, r) for _, r in docs.head(2).iterrows()})
    out = judge.judge(docs, max_spend=5)  # resumes the pending batch, then judges d2 and d3
    assert len(out) == 4
    assert [len(b) for b in client.submitted] == [2, 2]
    assert judge._pending() is None
