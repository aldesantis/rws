import numpy as np
import pandas as pd

from readwise_scorer.topics import decide, plan_topic_updates, system_prompt


def test_decide_keeps_top_and_caps():
    P = np.array([[0.1, 0.2, 0.3, np.nan], [0.9, 0.95, 0.99, 0.97]])
    assert decide(P, 0.5).tolist() == [[0, 0, 1, 0], [0, 1, 1, 1]]


def test_plan_topic_updates_only_untagged():
    pred = pd.DataFrame({"id": ["a", "b", "c"], "topics": [["topic-x"], ["topic-y"], ["topic-z"]]})
    current = {"a": ["other"], "b": ["topic-q"]}
    assert plan_topic_updates(pred, current, "topic-") == [{"id": "a", "tags": ["other", "topic-x"]}]


def test_system_prompt_is_stable():
    tagged = [{"title": f"T{i}", "tags": {"topic-a": {}}} for i in range(20)]
    assert system_prompt(tagged, ["topic-a"], "topic-") == system_prompt(tagged, ["topic-a"], "topic-")
    assert system_prompt(tagged, ["topic-a"], "topic-").count("  - ") == 8
