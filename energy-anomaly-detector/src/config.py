"""Configuration loading: built-in defaults merged with an optional YAML file."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from src.exceptions import ConfigError
from src.logger import get_logger

log = get_logger("config")

DEFAULT_CONFIG: dict[str, Any] = {
    "data": {
        "sep": ";",
        "na_values": ["?"],
        "datetime_format": "%d/%m/%Y %H:%M:%S",
        "target_column": "Global_active_power",
        "datetime_columns": ["Date", "Time"],
        "sample_path": "data/sample/sample_household_power.txt",
    },
    "validation": {"min_rows": 200, "max_missing_ratio": 0.6, "max_bad_datetime_ratio": 0.2},
    "cleaning": {
        "non_negative_columns": [
            "Global_active_power",
            "Global_reactive_power",
            "Voltage",
            "Global_intensity",
            "Sub_metering_1",
            "Sub_metering_2",
            "Sub_metering_3",
        ],
        "max_gap_fill": "3h",
    },
    "transform": {
        "resample_rule": "h",
        "sum_columns": ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"],
        "rolling_window": 24,
    },
    "model": {
        "contamination": 0.01,
        "n_estimators": 200,
        "random_state": 42,
        "zscore_threshold": 3.0,
    },
    "evaluation": {
        "enabled": True,
        "n_runs": 3,
        "injection_fraction": 0.01,
        "spike_mode": "additive",
        "spike_range": [1.5, 3.0],
        "drop_factor": 0.1,
        "seed": 123,
    },
    "output": {"directory": "outputs", "log_file": "logs/app.log", "log_level": "INFO"},
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def validate_config(cfg: dict[str, Any]) -> None:
    """Check that configuration values are sensible.

    Raises:
        ConfigError: if a value is out of range or has the wrong type.
    """
    problems: list[str] = []
    model = cfg["model"]
    ev = cfg["evaluation"]

    if not 0 < float(model["contamination"]) < 0.5:
        problems.append("model.contamination must be between 0 and 0.5")
    if int(model["n_estimators"]) < 10:
        problems.append("model.n_estimators must be at least 10")
    if float(model["zscore_threshold"]) <= 0:
        problems.append("model.zscore_threshold must be positive")
    if int(cfg["transform"]["rolling_window"]) < 2:
        problems.append("transform.rolling_window must be at least 2")
    if not 0 < float(ev["injection_fraction"]) < 0.5:
        problems.append("evaluation.injection_fraction must be between 0 and 0.5")
    if int(ev["n_runs"]) < 1:
        problems.append("evaluation.n_runs must be at least 1")
    low, high = ev["spike_range"]
    if not 0 < float(low) <= float(high):
        problems.append("evaluation.spike_range must be [low, high] with 0 < low <= high")
    if ev["spike_mode"] not in ("additive", "multiplicative"):
        problems.append("evaluation.spike_mode must be 'additive' or 'multiplicative'")
    if not 0 <= float(ev["drop_factor"]) < 1:
        problems.append("evaluation.drop_factor must be in [0, 1)")
    if int(cfg["validation"]["min_rows"]) < 10:
        problems.append("validation.min_rows must be at least 10")
    try:
        import pandas as pd

        pd.Timedelta(cfg["cleaning"]["max_gap_fill"])
    except (ValueError, TypeError):
        problems.append("cleaning.max_gap_fill must be a duration such as '3h'")

    if problems:
        raise ConfigError("Invalid configuration: " + "; ".join(problems))


def load_config(path: str | Path | None = "config.yaml") -> dict[str, Any]:
    """Load the configuration.

    Resolution order: built-in defaults, then ``path`` if it exists. A missing file is
    not an error (the defaults are used) so the project runs straight after cloning.

    Args:
        path: YAML file to read, or ``None`` to use the defaults only.

    Returns:
        The complete, validated configuration dictionary.

    Raises:
        ConfigError: if the file is not valid YAML or contains invalid values.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        file = Path(path)
        if file.exists():
            try:
                with file.open("r", encoding="utf-8") as handle:
                    user_cfg = yaml.safe_load(handle) or {}
            except (yaml.YAMLError, OSError) as exc:
                raise ConfigError(f"Cannot read configuration file '{file}': {exc}") from exc
            if not isinstance(user_cfg, dict):
                raise ConfigError(f"Configuration file '{file}' must contain a mapping.")
            cfg = _deep_merge(cfg, user_cfg)
            log.info("Loaded configuration from %s", file)
        else:
            log.info("Config file %s not found - using built-in defaults", file)
    validate_config(cfg)
    return cfg
