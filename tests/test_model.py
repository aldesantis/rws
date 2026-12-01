import numpy as np
import pandas as pd
import pytest

from readwise_scorer import model as m


def synthetic(n=90, seed=0, with_e=True):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    emb = rng.normal(size=(n, 40))
    emb[:, 0] += 2.0 * (y - 1)
    docs = pd.DataFrame(
        {"id": [f"d{i}" for i in range(n)], "word_count": 500 + 300 * y + rng.integers(0, 200, n), "n_words": 0}
    )
    E = pd.DataFrame(emb, columns=[f"e{i}" for i in range(40)])
    E.insert(0, "id", docs["id"])
    J = None
    if with_e:
        J = pd.DataFrame(
            {
                "id": docs["id"],
                "insight": 3,
                "originality": 3,
                "relevance": 3,
                "writing": 3,
                "p_high": 20 + 30 * (y == 2),
                "p_low": 20 + 30 * (y == 0),
            }
        )
    return m.design_matrix(docs, E, J), y


def test_variant_learns_signal_and_cutoffs_follow_base_rates():
    X, y = synthetic()
    rates = m.base_rates(y)
    v = m.fit_variant(X, y, m.FULL, rates)
    assert v.cv["auc_high"] > 0.8 and v.cv["auc_low"] > 0.8
    bands = m.to_bands(v.estimator.score(X), v.cutoffs)
    assert abs((bands == 0).mean() - rates["low"]) < 0.05


def test_bundle_uses_fallback_without_judgement_and_round_trips(tmp_path):
    X, y = synthetic()
    rates = m.base_rates(y)
    bundle = m.ScorerBundle(
        label_tags={"low": "l", "medium": "m", "high": "h"},
        base_rates=rates,
        embed_model="x",
        fallback=m.fit_variant(X, y, m.FALLBACK, rates),
        full=m.fit_variant(X, y, m.FULL, rates),
    )
    X.loc[:4, "E__p_high"] = np.nan
    pred = bundle.predict(X)
    assert (pred["model"][:5] == "B+L").all() and (pred["model"][5:] == "B+L+LLM").all()
    assert pred["score"].between(0, 2).all()
    bundle.save(tmp_path / "m.joblib")
    again = m.ScorerBundle.load(tmp_path / "m.joblib")
    pd.testing.assert_frame_equal(again.predict(X), pred)


def test_bundle_without_full_model():
    X, y = synthetic(with_e=False)
    rates = m.base_rates(y)
    bundle = m.ScorerBundle({}, rates, "x", m.fit_variant(X, y, m.FALLBACK, rates))
    assert set(bundle.predict(X)["model"]) == {"B+L"}


def test_check_labels():
    with pytest.raises(ValueError, match="high"):
        m.check_labels(np.array([0] * 20 + [1] * 20 + [2] * 3))
    m.check_labels(np.repeat([0, 1, 2], 10))
