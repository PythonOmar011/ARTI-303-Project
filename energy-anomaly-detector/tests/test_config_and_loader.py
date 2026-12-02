import io

import pandas as pd
import pytest

from src.config import load_config, validate_config
from src.data_loader import load_data
from src.exceptions import ConfigError, DataLoadError


def test_defaults_load_without_file():
    assert load_config("does_not_exist.yaml")["model"]["contamination"] == 0.01


def test_yaml_overrides_are_merged(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("model:\n  contamination: 0.02\n")
    cfg = load_config(f)
    assert cfg["model"]["contamination"] == 0.02
    assert cfg["model"]["n_estimators"] == 200  # untouched default


def test_invalid_config_raises(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("model:\n  contamination: 0.9\n")
    with pytest.raises(ConfigError):
        load_config(f)
    with pytest.raises(ConfigError):
        bad = load_config(None)
        bad["evaluation"]["spike_mode"] = "nonsense"
        validate_config(bad)


def test_load_uci_text_parses_dates_and_missing(cfg, uci_buffer):
    df, meta = load_data(uci_buffer, cfg)
    assert df.index.name == "datetime" and df.index[0].day == 1
    assert meta["rows_loaded"] == 28 * 1440
    assert df["Global_active_power"].isna().sum() == 4  # '?' became NaN
    assert meta["bad_datetime_rows"] == 0


def test_load_generic_csv(cfg):
    text = "timestamp,Global_active_power\n" + "\n".join(
        f"2007-01-01 {h:02d}:00:00,{1 + h / 10}" for h in range(24)
    )
    df, meta = load_data(io.BytesIO(text.encode()), cfg)
    assert len(df) == 24 and meta["separator"] == ","
    assert df.index[0] == pd.Timestamp("2007-01-01 00:00:00")


def test_iso_dates_are_not_read_day_first(cfg):
    """2007-06-02 must be 2 June, not 6 February."""
    text = "datetime,Global_active_power\n2007-06-02 00:00:00,1\n2007-06-02 01:00:00,2\n"
    df, _ = load_data(io.BytesIO(text.encode()), cfg)
    assert df.index[0] == pd.Timestamp("2007-06-02 00:00:00")


def test_bad_timestamps_are_dropped_and_counted(cfg):
    text = "datetime,Global_active_power\n2007-01-01 00:00:00,1\nnot-a-date,2\n2007-01-01 02:00:00,3\n"
    df, meta = load_data(io.BytesIO(text.encode()), cfg)
    assert len(df) == 2 and meta["bad_datetime_rows"] == 1


@pytest.mark.parametrize(
    "content",
    [b"", b"Date;Time;Global_active_power\n", b"foo,bar\n1,2\n"],
)
def test_unusable_files_raise_load_error(cfg, content):
    with pytest.raises(DataLoadError):
        load_data(io.BytesIO(content), cfg)


def test_missing_file_raises(cfg):
    with pytest.raises(DataLoadError):
        load_data("no/such/file.txt", cfg)
