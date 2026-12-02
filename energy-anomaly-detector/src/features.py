"""Step 6 of the workflow - TRANSFORM (part 2: feature engineering).

The features describe each hour *in context*: how far it is from what is typical for the
same weekday/hour, and from the recent past. This is what lets the model tell a normal
evening peak from an abnormal midday spike.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

#: Columns fed to the Isolation Forest.
FEATURE_COLUMNS = [
    "lr_profile",
    "lr_roll",
    "lr_diff",
    "profile_dev",
    "roll_dev",
    "hour_sin",
    "hour_cos",
    "is_weekend",
]

_EPS = 0.1  # kW offset so log-ratios stay finite when consumption is near zero


def build_features(hourly: pd.DataFrame, cfg: dict[str, Any], target: str) -> pd.DataFrame:
    """Create model features from the hourly data.

    Args:
        hourly: Cleaned, resampled data with a ``DatetimeIndex``.
        cfg: Project configuration.
        target: Column that is monitored.

    Returns:
        A DataFrame (same index) with ``value``, ``profile_median`` and the other
        engineered columns (absolute and relative deviations from typical behaviour). Rows are never dropped; missing values become 0.
    """
    idx = hourly.index
    value = hourly[target].astype(float)
    step = pd.Timedelta(pd.tseries.frequencies.to_offset(cfg["transform"]["resample_rule"]))
    window = int(cfg["transform"]["rolling_window"])

    feats = pd.DataFrame(index=idx)
    feats["value"] = value

    # Typical value for the same weekday and hour (robust median).
    slot = pd.Series(list(zip(idx.dayofweek, idx.hour)), index=idx)
    feats["profile_median"] = value.groupby(slot).transform("median")
    feats["profile_dev"] = value - feats["profile_median"]

    # Recent past, excluding the current point so a spike cannot hide itself.
    previous = value.shift(1)
    rolling = previous.rolling(step * window, min_periods=3)
    feats["rolling_mean"] = rolling.mean()
    feats["rolling_std"] = rolling.std()
    feats["roll_dev"] = value - feats["rolling_mean"]

    jump = value.diff()
    contiguous = idx.to_series().diff() == step
    feats["diff_1"] = jump.where(contiguous, 0.0)

    hours = idx.hour + idx.minute / 60.0
    feats["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    feats["is_weekend"] = (idx.dayofweek >= 5).astype(float)

    # Relative (log-ratio) deviations: "2.5x the usual" means the same at 0.3 kW and 3 kW.
    typical_now = feats["profile_median"]
    recent = feats["rolling_mean"].fillna(value)
    last = value.shift(1).where(contiguous, value).fillna(value)
    feats["lr_profile"] = np.log((value + _EPS) / (typical_now + _EPS))
    feats["lr_roll"] = np.log((value + _EPS) / (recent + _EPS))
    feats["lr_diff"] = np.log((value + _EPS) / (last + _EPS))

    fill_cols = ["rolling_mean", "rolling_std", "roll_dev", "diff_1", "profile_dev"]
    feats[fill_cols] = feats[fill_cols].fillna(0.0)
    return feats
