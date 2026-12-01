"""Generate sklearn reference fixtures for the TypeScript port of the B+L scorer (aldesantis/rws).

Run with `uv run python scripts/make_fixtures.py <out_dir>`. Writes, into <out_dir>:
  sklearn-logistic.json   class-weighted L2 logistic regressions (balanced and imbalanced classes)
  sklearn-pca.json        StandardScaler + PCA(whiten) on wide (n < p) and tall (n > p) data
  sklearn-auc.json        roc_auc_score with tied scores
  sklearn-scorer.json     the whole B+L two-threshold model, as evaluate.TwoThreshold fits it (tall: n > p)
  sklearn-scorer-wide.json  the same model on wide data (n < p), the shape production has
  sklearn-scaler.json     StandardScaler, including constant columns with large values

Inputs are rounded to 6 decimals before fitting, so the JSON holds exactly what sklearn saw.
Logistic regressions are fitted to a tight tolerance so the reference is the true optimum
rather than lbfgs's default stopping point.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 20261129


def lr(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", tol=1e-12, max_iter=100_000)


def tolist(a):
    a = np.asarray(a, dtype=float)
    return [None if np.isnan(v) else float(v) for v in a.ravel()] if a.ndim == 1 else [tolist(r) for r in a]


def logistic_cases(rng):
    cases = []
    for name, n, d, pos_rate, C in [
        ("balanced", 120, 8, 0.5, 1.0),
        ("imbalanced", 160, 12, 0.18, 0.1),
        ("scorer_shape", 200, 33, 0.3, 0.01),
    ]:
        X = np.round(rng.normal(size=(n, d)), 6)
        w = rng.normal(size=d)
        logits = X @ w * 0.7 + np.log(pos_rate / (1 - pos_rate))
        y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
        m = lr(C).fit(X, y)
        # Cross-check the optimum with a second solver.
        m2 = LogisticRegression(C=C, class_weight="balanced", solver="newton-cg", tol=1e-12, max_iter=100_000).fit(X, y)
        assert np.allclose(m.coef_, m2.coef_, atol=1e-7), name
        cases.append({
            "name": name, "C": C, "X": tolist(X), "y": y.tolist(),
            "coef": tolist(m.coef_[0]), "intercept": float(m.intercept_[0]),
            "proba": tolist(m.predict_proba(X)[:, 1]),
        })
    return cases


def pca_cases(rng):
    cases = []
    for name, n, p, k in [("wide", 40, 120, 8), ("tall", 90, 12, 5)]:
        latent = rng.normal(size=(n, 6)) @ rng.normal(size=(6, p))
        X = np.round(latent + 0.3 * rng.normal(size=(n, p)) + rng.normal(size=p) * 3, 6)
        X_new = np.round(rng.normal(size=(7, p)) * 2, 6)
        sc = StandardScaler().fit(X)
        pca = PCA(k, whiten=True, svd_solver="full").fit(sc.transform(X))
        cases.append({
            "name": name, "k": k, "X": tolist(X), "X_new": tolist(X_new),
            "scaler_mean": tolist(sc.mean_), "scaler_scale": tolist(sc.scale_),
            "components": tolist(pca.components_),
            "explained_variance": tolist(pca.explained_variance_),
            "transformed": tolist(pca.transform(sc.transform(X))),
            "transformed_new": tolist(pca.transform(sc.transform(X_new))),
        })
    return cases


def auc_cases(rng):
    cases = []
    for name, n, ties in [("continuous", 50, False), ("ties", 80, True)]:
        y = (rng.random(n) < 0.35).astype(int)
        s = rng.normal(size=n) + y * 0.8
        if ties:
            s = np.round(s * 2) / 2
        s = np.round(s, 6)
        cases.append({"name": name, "y": y.tolist(), "scores": tolist(s), "auc": float(roc_auc_score(y, s))})
    return cases


def scaler_case(rng):
    n, p = 50, 6
    X = np.round(rng.normal(size=(n, p)) * rng.uniform(0.5, 50, size=p) + rng.normal(size=p) * 100, 6)
    X[:, 1] = 123456789.123  # constant with a large value: rounding noise must not become its scale
    X[:, 4] = 0.1  # constant with a value that is not exact in binary
    sc = StandardScaler().fit(X)
    X_new = np.round(rng.normal(size=(5, p)) * 10, 6)
    return {
        "X": tolist(X), "X_new": tolist(X_new),
        "mean": tolist(sc.mean_), "scale": tolist(sc.scale_), "var": tolist(sc.var_),
        "transformed_new": tolist(sc.transform(X_new)),
    }


def scorer_case(rng, n=160, p=64, n_test=30):
    """evaluate.TwoThreshold with blocks ("B", "L"), C=0.01, pca_k=32."""
    y = rng.choice([0, 1, 2], size=n + n_test, p=[0.16, 0.6, 0.24])
    direction = rng.normal(size=p)
    E = rng.normal(size=(n + n_test, p)) + np.outer(y - 1, direction) * 0.4
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    E = np.round(E, 6)
    wc = np.round(np.exp(rng.normal(7, 1, size=n + n_test) + (y - 1) * 0.3))
    wc[rng.random(n + n_test) < 0.05] = np.nan  # missing word counts get median-imputed
    cols = [f"e{i}" for i in range(p)]
    import pandas as pd

    df = pd.DataFrame(E, columns=cols)
    df["wc"] = wc
    pre = ColumnTransformer([
        ("B", Pipeline([("sc", StandardScaler()), ("pca", PCA(32, whiten=True, svd_solver="full"))]), cols),
        ("L", Pipeline([("imp", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), ["wc"]),
    ], sparse_threshold=0.0)
    tr, te = slice(0, n), slice(n, None)
    pre.fit(df.iloc[tr])
    Z = pre.transform(df)
    m_med = lr(0.01).fit(Z[tr], (y[tr] >= 1).astype(int))
    m_high = lr(0.01).fit(Z[tr], (y[tr] == 2).astype(int))
    score = m_med.predict_proba(Z)[:, 1] + m_high.predict_proba(Z)[:, 1]
    return {
        "C": 0.01, "pca_k": 32,
        "train": {"embeddings": tolist(E[tr]), "word_count": tolist(wc[tr]), "label": y[tr].tolist()},
        "test": {"embeddings": tolist(E[te]), "word_count": tolist(wc[te]), "label": y[te].tolist()},
        "features_test": tolist(Z[te]),
        "coef_med": tolist(m_med.coef_[0]), "intercept_med": float(m_med.intercept_[0]),
        "coef_high": tolist(m_high.coef_[0]), "intercept_high": float(m_high.intercept_[0]),
        "score_train": tolist(score[tr]), "score_test": tolist(score[te]),
        "cutoffs": tolist(np.percentile(score[tr], [16, 76])),
    }


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    meta = {"sklearn": sklearn.__version__, "numpy": np.__version__, "seed": SEED}
    for fname, payload in [
        ("sklearn-logistic.json", {"cases": logistic_cases(rng)}),
        ("sklearn-pca.json", {"cases": pca_cases(rng)}),
        ("sklearn-auc.json", {"cases": auc_cases(rng)}),
        ("sklearn-scorer.json", scorer_case(rng)),
        # Later cases draw from their own generator, so adding one leaves the earlier files unchanged.
        ("sklearn-scorer-wide.json", scorer_case(np.random.default_rng(SEED + 1), n=120, p=256, n_test=30)),
        ("sklearn-scaler.json", scaler_case(np.random.default_rng(SEED + 2))),
    ]:
        (out / fname).write_text(json.dumps({"meta": meta, **payload}))
        print(f"wrote {out / fname}")


if __name__ == "__main__":
    main()
