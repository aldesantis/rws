"""The scorer: two logistic regressions over content (B), length (L) and, optionally, Claude's judgement (E).

- B: the 1,024-number bge-m3 embedding, standardised and reduced to 32 whitened PCA components.
- L: log1p(word count), standardised.
- E: Claude's six numbers, median-imputed with missing-value flags, standardised.

One regression predicts P(label >= medium), the other P(label = high), both balanced and
strongly regularised (C = 0.01). The score is their sum, from 0 to 2. Two cut-offs, at the
training scores' percentiles matching your low and high base rates, turn it into three bands.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import __version__
from .documents import length
from .judge import NUMERIC_FIELDS

SEED = 20261129
C = 0.01
PCA_COMPONENTS = 32
MIN_PER_LABEL = 10
LABELS = ("low", "medium", "high")
FULL, FALLBACK = ("B", "L", "E"), ("B", "L")


def design_matrix(docs: pd.DataFrame, embeddings: pd.DataFrame, judgements: pd.DataFrame | None) -> pd.DataFrame:
    """One row per document in `docs`, with columns L__word_count, B__e*, and E__* when judgements are given."""
    X = pd.DataFrame({"id": docs["id"].astype(str).to_numpy(), "L__word_count": length(docs).to_numpy()})
    ecols = [c for c in embeddings.columns if re.fullmatch(r"e\d+", c)]
    X = X.merge(embeddings[["id", *ecols]].rename(columns={c: f"B__{c}" for c in ecols}), on="id", how="left")
    if judgements is not None:
        E = judgements[["id", *NUMERIC_FIELDS]].rename(columns={c: f"E__{c}" for c in NUMERIC_FIELDS})
        X = X.merge(E, on="id", how="left")
    return X


def block_columns(X: pd.DataFrame) -> dict[str, list[str]]:
    return {b: [c for c in X.columns if c.startswith(f"{b}__")] for b in ("B", "L", "E")}


def has_judgement(X: pd.DataFrame) -> np.ndarray:
    cols = block_columns(X)["E"]
    return X[cols].notna().all(axis=1).to_numpy() if cols else np.zeros(len(X), dtype=bool)


def _preprocessor(blocks: tuple[str, ...], cols: dict[str, list[str]], n_samples: int) -> ColumnTransformer:
    parts = []
    if "B" in blocks:
        k = min(PCA_COMPONENTS, len(cols["B"]), n_samples - 1)
        pca = PCA(k, whiten=True, random_state=SEED)
        parts.append(("B", Pipeline([("scale", StandardScaler()), ("pca", pca)]), cols["B"]))
    if "L" in blocks:
        steps = [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]
        parts.append(("L", Pipeline(steps), cols["L"]))
    if "E" in blocks:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]
        parts.append(("E", Pipeline(steps), cols["E"]))
    return ColumnTransformer(parts, sparse_threshold=0.0)


class TwoThreshold(BaseEstimator):
    """score = P(label >= medium) + P(label = high), from two regressions sharing one preprocessor."""

    def __init__(self, blocks: tuple[str, ...] = FULL, C: float = C):
        self.blocks = blocks
        self.C = C

    def _clf(self) -> LogisticRegression:
        return LogisticRegression(C=self.C, class_weight="balanced", max_iter=5000)

    def fit(self, X: pd.DataFrame, y) -> TwoThreshold:
        y = np.asarray(y)
        self.pre_ = _preprocessor(self.blocks, block_columns(X), len(X)).fit(X)
        Z = self.pre_.transform(X)
        self.at_least_medium_ = self._clf().fit(Z, (y >= 1).astype(int))
        self.high_ = self._clf().fit(Z, (y == 2).astype(int))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:  # type: ignore[override]
        Z = self.pre_.transform(X)
        return self.at_least_medium_.predict_proba(Z)[:, 1] + self.high_.predict_proba(Z)[:, 1]


def cross_validate(X: pd.DataFrame, y: np.ndarray, blocks: tuple[str, ...], folds: int = 5) -> dict[str, float]:
    """Out-of-fold AUC for high-vs-rest and low-vs-rest."""
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        oof[te] = TwoThreshold(blocks).fit(X.iloc[tr], y[tr]).score(X.iloc[te])
    return {"auc_high": float(roc_auc_score(y == 2, oof)), "auc_low": float(roc_auc_score(y == 0, -oof))}


def check_labels(y: np.ndarray) -> None:
    counts = np.bincount(y, minlength=3)
    short = [f"{LABELS[i]} ({counts[i]})" for i in range(3) if counts[i] < MIN_PER_LABEL]
    if short:
        raise ValueError(f"need at least {MIN_PER_LABEL} labelled documents per rating; too few: {', '.join(short)}")


@dataclass
class Variant:
    estimator: TwoThreshold
    cutoffs: tuple[float, float]
    cv: dict[str, float]


@dataclass
class ScorerBundle:
    """Everything `predict-score` needs, saved as one joblib file."""

    label_tags: dict[str, str]
    base_rates: dict[str, float]
    embed_model: str
    fallback: Variant
    full: Variant | None = None
    n_labels: int = 0
    trained_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    version: str = __version__

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> ScorerBundle:
        return joblib.load(path)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """id, score, band (0 low, 1 medium, 2 high) and model for each row.

        Rows with a complete Claude judgement use the full model, the rest the B+L fallback:
        imputed judgements would pull every score toward medium.
        """
        out = pd.DataFrame({"id": X["id"].to_numpy()})
        score = np.full(len(X), np.nan)
        band = np.zeros(len(X), dtype=int)
        model = np.full(len(X), "B+L", dtype=object)
        use_full = has_judgement(X) if self.full is not None else np.zeros(len(X), dtype=bool)
        for variant, mask, name in ((self.fallback, ~use_full, "B+L"), (self.full, use_full, "B+L+LLM")):
            if variant is None or not mask.any():
                continue
            s = variant.estimator.score(X[mask])
            score[mask], band[mask], model[mask] = s, to_bands(s, variant.cutoffs), name
        out["score"], out["band"], out["model"] = score, band, model
        return out


def to_bands(scores: np.ndarray, cutoffs: tuple[float, float]) -> np.ndarray:
    return np.where(scores < cutoffs[0], 0, np.where(scores > cutoffs[1], 2, 1))


def base_rates(y: np.ndarray) -> dict[str, float]:
    counts = np.bincount(y, minlength=3) / len(y)
    return {LABELS[i]: float(counts[i]) for i in range(3)}


def fit_variant(X: pd.DataFrame, y: np.ndarray, blocks: tuple[str, ...], rates: dict[str, float]) -> Variant:
    cv = cross_validate(X, y, blocks)
    est = TwoThreshold(blocks).fit(X, y)
    train_scores = est.score(X)
    lo, hi = np.percentile(train_scores, [100 * rates["low"], 100 * (1 - rates["high"])])
    return Variant(est, (float(lo), float(hi)), cv)
