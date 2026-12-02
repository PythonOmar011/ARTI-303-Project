"""Shared fixtures: small synthetic datasets in the UCI file layout."""

import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # relative paths (sample data, config) resolve from the project root

from src.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    """Default configuration, quick evaluation settings."""
    c = load_config(None)
    c["evaluation"]["n_runs"] = 2
    c["model"]["n_estimators"] = 50
    return c


def make_minute_frame(days: int = 28, seed: int = 0) -> pd.DataFrame:
    """Minute-level data with a daily + weekly pattern, as in the UCI dataset."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2007-01-01", periods=days * 1440, freq="min")
    hour = idx.hour + idx.minute / 60
    base = 0.4 + 1.2 * np.exp(-((hour - 19) ** 2) / 8) + 0.3 * (idx.dayofweek >= 5)
    power = np.clip(base + rng.normal(0, 0.08, len(idx)), 0.05, None)
    return pd.DataFrame(
        {
            "Global_active_power": power,
            "Global_reactive_power": power * 0.1,
            "Voltage": 240 + rng.normal(0, 1, len(idx)),
            "Global_intensity": power * 4.2,
            "Sub_metering_1": rng.integers(0, 2, len(idx)).astype(float),
            "Sub_metering_2": rng.integers(0, 2, len(idx)).astype(float),
            "Sub_metering_3": rng.integers(0, 18, len(idx)).astype(float),
        },
        index=idx,
    )


def to_uci_text(frame: pd.DataFrame, missing_rows=()) -> str:
    """Serialise a frame in the UCI text layout (d/m/yyyy;HH:MM:SS, '?' = missing)."""
    out = frame.copy()
    out.insert(0, "Time", out.index.strftime("%H:%M:%S"))
    out.insert(0, "Date", [f"{d.day}/{d.month}/{d.year}" for d in out.index])
    out = out.astype(object)
    for row in missing_rows:
        out.iloc[row, 2:] = "?"
    return out.to_csv(sep=";", index=False)


@pytest.fixture(scope="session")
def minute_frame():
    return make_minute_frame()


@pytest.fixture()
def uci_buffer(minute_frame):
    """File-like object holding the synthetic data with a few missing readings."""
    text = to_uci_text(minute_frame, missing_rows=[10, 11, 12, 5000])
    buf = io.BytesIO(text.encode())
    buf.name = "synthetic.txt"
    return buf
