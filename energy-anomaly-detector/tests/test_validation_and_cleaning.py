import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_data, fill_short_gaps, resample_data
from src.data_loader import load_data
from src.exceptions import DataValidationError
from src.validation import ensure_valid, validate_dataframe

T = "Global_active_power"


def test_valid_data_passes(cfg, minute_frame):
    report = validate_dataframe(minute_frame, cfg, T)
    assert report.ok and report.stats["rows"] == len(minute_frame)


def test_unknown_target_is_an_error(cfg, minute_frame):
    assert not validate_dataframe(minute_frame, cfg, "nope").ok


def test_too_short_and_constant_data_fail(cfg, minute_frame):
    assert not validate_dataframe(minute_frame.head(20), cfg, T).ok
    const = minute_frame.head(500).copy()
    const[T] = 1.0
    with pytest.raises(DataValidationError):
        ensure_valid(validate_dataframe(const, cfg, T))


def test_too_coarse_sampling_is_rejected(cfg):
    idx = pd.date_range("2007-01-01", periods=300, freq="D")
    df = pd.DataFrame({T: np.random.default_rng(0).random(300)}, index=idx)
    report = validate_dataframe(df, cfg, T)
    assert any("coarser" in e for e in report.errors)


def test_excess_missing_values_fail(cfg, minute_frame):
    df = minute_frame.head(1000).copy()
    df.iloc[:700, 0] = np.nan
    assert not validate_dataframe(df, cfg, T).ok


def test_short_gaps_filled_long_gaps_kept():
    idx = pd.date_range("2007-01-01", periods=20, freq="min")
    s = pd.Series(np.arange(20, dtype=float), index=idx)
    s.iloc[3:5] = np.nan      # 2-long gap  -> filled
    s.iloc[10:18] = np.nan    # 8-long gap  -> kept
    filled, n = fill_short_gaps(s, max_steps=3)
    assert n == 2 and filled.iloc[3] == pytest.approx(3.0)
    assert filled.iloc[10:18].isna().all()


def test_clean_removes_duplicates_and_negatives(cfg, minute_frame):
    df = minute_frame.head(2000).copy()
    df = pd.concat([df, df.iloc[[5]]])          # duplicate timestamp
    df.iloc[100, df.columns.get_loc(T)] = -3.0  # impossible reading
    clean, rep = clean_data(df, cfg, T)
    assert rep["duplicates_removed"] == 1 and rep["negatives_set_missing"] == 1
    assert clean[T].notna().all() and clean.index.is_unique and (clean[T] >= 0).all()


def test_resample_sums_submeters_and_averages_power(cfg, minute_frame):
    hourly = resample_data(minute_frame.head(120), cfg, T)
    assert len(hourly) == 2
    assert hourly["Sub_metering_3"].iloc[0] == minute_frame["Sub_metering_3"].iloc[:60].sum()
    assert hourly[T].iloc[0] == pytest.approx(minute_frame[T].iloc[:60].mean())
