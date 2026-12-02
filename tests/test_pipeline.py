import pandas as pd

from readwise_scorer.pipeline import Context, fetch_labelled, plan_tag_updates, score, train
from readwise_scorer.settings import DEFAULT_LABEL_TAGS, Paths

from .conftest import FakeAnthropic, FakeEmbedder, FakeReadwise, make_doc, rated_library


def context(tmp_path, docs):
    return Context(paths=Paths.under(tmp_path), client=FakeReadwise(docs), log=lambda *_: None, embedder=FakeEmbedder())


def test_fetch_labelled_skips_conflicts_and_highlights(tmp_path):
    docs = [
        make_doc("a", "x", tags=["score-high"]),
        make_doc("b", "x", tags=["score-high", "score-low"]),
        make_doc("c", "x", tags=["score-low"], category="highlight"),
    ]
    df = fetch_labelled(context(tmp_path, docs), DEFAULT_LABEL_TAGS, refresh=True)
    assert df["id"].tolist() == ["a"] and df["label"].tolist() == [2]


def test_train_and_score_end_to_end(tmp_path):
    later = [
        make_doc("new-great", "great " * 30 + "filler " * 400, location="later"),
        make_doc("new-bad", "bad " * 30, location="later"),
        make_doc("already-rated", "great", location="later", tags=["score-high"]),
    ]
    ctx = context(tmp_path, rated_library() + later)
    claude = FakeAnthropic()
    bundle = train(ctx, DEFAULT_LABEL_TAGS, use_llm=True, max_spend=5, anthropic_client=claude)
    assert bundle.full is not None and bundle.full.cv["auc_high"] > 0.8
    assert Paths.under(tmp_path).model.exists()

    pred = score(ctx, bundle, ["later"], use_llm=True, max_spend=5, anthropic_client=claude)
    assert pred["id"].tolist() == ["new-great", "new-bad"]
    assert pred["band"].tolist() == [2, 0]
    assert set(pred["model"]) == {"B+L+LLM"} and pred["reason"].notna().all()
    assert len(claude.submitted) == 2  # one batch for training, one for the two new documents
    assert Paths.under(tmp_path).predictions.exists()


def test_score_skips_predicted_unless_rescore(tmp_path):
    later = [
        make_doc("new", "great " * 30, location="later"),
        make_doc("predicted", "bad " * 30, location="later", tags=["pred-low"]),
        make_doc("other-prefix", "bad " * 30, location="later", tags=["mine-low"]),
    ]
    ctx = context(tmp_path, rated_library() + later)
    bundle = train(ctx, DEFAULT_LABEL_TAGS, use_llm=False, max_spend=0)
    assert set(score(ctx, bundle, ["later"], use_llm=False, max_spend=0)["id"]) == {"new", "other-prefix"}
    assert set(score(ctx, bundle, ["later"], use_llm=False, max_spend=0, prefix="mine-")["id"]) == {"new", "predicted"}
    rescored = score(ctx, bundle, ["later"], use_llm=False, max_spend=0, rescore=True)
    assert set(rescored["id"]) == {"new", "predicted", "other-prefix"}


def test_train_without_llm(tmp_path):
    ctx = context(tmp_path, rated_library())
    bundle = train(ctx, DEFAULT_LABEL_TAGS, use_llm=False, max_spend=0)
    assert bundle.full is None


def test_plan_tag_updates():
    pred = pd.DataFrame({"id": ["a", "b", "c", "d", "e"], "band": [2, 0, 1, 2, 1]})
    current = {
        "a": ["keep", "pred-low"],  # band changed: swap the prediction tag
        "b": ["pred-low"],  # already right
        "c": ["score-medium"],  # rated by hand since: leave alone
        "d": ["pred-lowkey"],  # not one of ours: keep it
    }  # e disappeared
    updates = plan_tag_updates(pred, current, set(DEFAULT_LABEL_TAGS.values()), "pred-")
    assert updates == [{"id": "a", "tags": ["keep", "pred-high"]}, {"id": "d", "tags": ["pred-lowkey", "pred-high"]}]
