"""Where rws keeps its data, and the defaults every command shares."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LABEL_TAGS = {"low": "score-low", "medium": "score-medium", "high": "score-high"}
DEFAULT_PREDICTION_PREFIX = "pred-"
DEFAULT_LOCATIONS = ("later",)


def _xdg(variable: str, fallback: str) -> Path:
    """An XDG base directory: the variable when it holds an absolute path, else its default under ~."""
    value = os.environ.get(variable, "")
    return Path(value) if os.path.isabs(value) else Path.home() / fallback


@dataclass(frozen=True)
class Paths:
    """Where rws keeps each kind of file.

    `data` holds the model, `state` what took a run (or money) to produce, such as Claude's
    judgements and the predictions, and `cache` what can be downloaded or computed again.
    """

    data: Path
    state: Path
    cache: Path

    @classmethod
    def under(cls, root: Path) -> Paths:
        """Everything in one folder (`--data-dir` or `RWS_DATA_DIR`)."""
        return cls(root, root, root)

    @classmethod
    def default(cls) -> Paths:
        """`RWS_DATA_DIR` if set, otherwise the XDG base directories."""
        if root := os.environ.get("RWS_DATA_DIR"):
            return cls.under(Path(root))
        return cls(
            data=_xdg("XDG_DATA_HOME", ".local/share") / "rws",
            state=_xdg("XDG_STATE_HOME", ".local/state") / "rws",
            cache=_xdg("XDG_CACHE_HOME", ".cache") / "rws",
        )

    @property
    def raw(self) -> Path:
        return self.cache / "raw"

    @property
    def embeddings(self) -> Path:
        return self.cache / "embeddings"

    @property
    def judgements(self) -> Path:
        return self.state / "judgements"

    @property
    def topics(self) -> Path:
        return self.state / "topics"

    @property
    def model(self) -> Path:
        return self.data / "model.joblib"

    @property
    def predictions(self) -> Path:
        return self.state / "predictions.csv"

    @property
    def topic_predictions(self) -> Path:
        return self.state / "topic_predictions.csv"
