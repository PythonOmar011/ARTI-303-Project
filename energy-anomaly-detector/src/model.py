"""Step of the workflow - AI METHOD.

* :class:`AnomalyDetector` - Isolation Forest (unsupervised ML) on contextual features.
* :func:`zscore_baseline`  - simple rolling z-score detector used for comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.exceptions import ModelError
from src.features import FEATURE_COLUMNS
from src.logger import get_logger

log = get_logger("model")

_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


class AnomalyDetector:
    """Isolation Forest wrapped in a scaling pipeline.

    Isolation Forest isolates observations with random splits; points that need few
    splits are unusual. It needs no labelled anomalies, which suits this dataset.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        mcfg = cfg["model"]
        self.contamination = float(mcfg["contamination"])
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "forest",
                    IsolationForest(
                        n_estimators=int(mcfg["n_estimators"]),
                        contamination=self.contamination,
                        random_state=int(mcfg["random_state"]),
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self._fitted = False

    @staticmethod
    def _matrix(features: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
        if missing:
            raise ModelError(f"Missing feature columns: {missing}")
        return features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def fit(self, features: pd.DataFrame) -> "AnomalyDetector":
        """Train on ``features``.

        Raises:
            ModelError: if there are too few rows to train.
        """
        if len(features) < 50:
            raise ModelError(f"Need at least 50 rows to train, got {len(features)}.")
        self.pipeline.fit(self._matrix(features))
        self._fitted = True
        log.info("Isolation Forest trained on %d rows", len(features))
        return self

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Score every row.

        Returns:
            DataFrame with ``anomaly_score`` (higher = more unusual) and boolean
            ``is_anomaly``.
        """
        if not self._fitted:
            raise ModelError("Call fit() before predict().")
        matrix = self._matrix(features)
        scores = -self.pipeline.score_samples(matrix)
        flags = self.pipeline.predict(matrix) == -1
        return pd.DataFrame({"anomaly_score": scores, "is_anomaly": flags}, index=features.index)

    def fit_predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Convenience: :meth:`fit` then :meth:`predict` on the same data."""
        return self.fit(features).predict(features)

    def save(self, path: str | Path) -> None:
        """Persist the trained pipeline with joblib."""
        if not self._fitted:
            raise ModelError("Nothing to save: model is not fitted.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    def load(self, path: str | Path) -> "AnomalyDetector":
        """Load a pipeline previously stored with :meth:`save`."""
        try:
            self.pipeline = joblib.load(path)
        except (OSError, ValueError) as exc:
            raise ModelError(f"Could not load model from {path}: {exc}") from exc
        self._fitted = True
        return self


def zscore_baseline(features: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Rolling z-score detector: flag hours far from the recent mean.

    Returns:
        DataFrame with ``anomaly_score`` (|z|) and boolean ``is_anomaly``.
    """
    std = features["rolling_std"].replace(0, np.nan)
    z = (features["roll_dev"] / std).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return pd.DataFrame({"anomaly_score": z.abs(), "is_anomaly": z.abs() > threshold}, index=features.index)


def describe_anomalies(features: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Build a human-readable table of the flagged hours, most unusual first."""
    flagged = features.loc[flags["is_anomaly"]].join(flags[["anomaly_score"]])
    if flagged.empty:
        return pd.DataFrame(
            columns=["value", "typical", "ratio", "direction", "anomaly_score", "explanation"]
        )
    typical = flagged["profile_median"]
    ratio = (flagged["value"] / typical.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    direction = np.where(flagged["profile_dev"] >= 0, "spike", "drop")
    when = [f"{_DAYS[ts.dayofweek]} {ts.hour:02d}:00" for ts in flagged.index]
    explanation = [
        f"{v:.2f} vs typical {t:.2f} for {w}" for v, t, w in zip(flagged["value"], typical, when)
    ]
    table = pd.DataFrame(
        {
            "value": flagged["value"].round(3),
            "typical": typical.round(3),
            "ratio": ratio.round(2),
            "direction": direction,
            "anomaly_score": flagged["anomaly_score"].round(4),
            "explanation": explanation,
        },
        index=flagged.index,
    )
    return table.sort_values("anomaly_score", ascending=False)
