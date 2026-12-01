"""Where rws keeps its data, and the defaults every command shares."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_data_dir

DEFAULT_LABEL_TAGS = {"low": "score-low", "medium": "score-medium", "high": "score-high"}
DEFAULT_PREDICTION_PREFIX = "pred-"
DEFAULT_LOCATIONS = ("later",)


def default_data_dir() -> Path:
    return Path(os.environ.get("RWS_DATA_DIR") or user_data_dir("rws", appauthor=False))


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def embeddings(self) -> Path:
        return self.root / "embeddings"

    @property
    def judgements(self) -> Path:
        return self.root / "judgements"

    @property
    def topics(self) -> Path:
        return self.root / "topics"

    @property
    def model(self) -> Path:
        return self.root / "model.joblib"

    @property
    def spend(self) -> Path:
        return self.root / "spend.json"

    @property
    def predictions(self) -> Path:
        return self.root / "predictions.csv"

    @property
    def topic_predictions(self) -> Path:
        return self.root / "topic_predictions.csv"
