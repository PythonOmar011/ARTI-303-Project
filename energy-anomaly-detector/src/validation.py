"""Step 2 of the workflow - VALIDATE.

Runs a list of checks and returns a structured report. ``ensure_valid`` turns blocking
problems into a :class:`DataValidationError` with a clear, user-facing message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.exceptions import DataValidationError
from src.logger import get_logger

log = get_logger("validation")


@dataclass
class ValidationReport:
    """Outcome of :func:`validate_dataframe`."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """``True`` when no blocking error was found."""
        return not self.errors


def validate_dataframe(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    target: str,
    meta: dict[str, Any] | None = None,
) -> ValidationReport:
    """Check that ``df`` is suitable for anomaly detection.

    Args:
        df: Loaded data (timestamp index, numeric columns).
        cfg: Project configuration.
        target: Name of the column that will be monitored.
        meta: Optional loader metadata (bad timestamp counts).

    Returns:
        A :class:`ValidationReport` with errors (blocking), warnings and statistics.
    """
    rep = ValidationReport()
    vcfg = cfg["validation"]
    meta = meta or {}

    if df.empty:
        rep.errors.append("The dataset is empty.")
        return rep
    if target not in df.columns:
        rep.errors.append(f"Target column '{target}' not found. Available: {list(df.columns)}")
        return rep
    if len(df) < vcfg["min_rows"]:
        rep.errors.append(f"Only {len(df)} rows; at least {vcfg['min_rows']} are required.")

    raw_rows = max(int(meta.get("rows_raw", len(df))), 1)
    bad_ratio = meta.get("bad_datetime_rows", 0) / raw_rows
    if bad_ratio > vcfg["max_bad_datetime_ratio"]:
        rep.errors.append(f"{bad_ratio:.0%} of timestamps could not be parsed.")
    elif bad_ratio > 0:
        rep.warnings.append(f"{meta['bad_datetime_rows']} rows with unparsable timestamps were dropped.")

    series = df[target]
    missing_ratio = float(series.isna().mean())
    if missing_ratio > vcfg["max_missing_ratio"]:
        rep.errors.append(f"{missing_ratio:.0%} of '{target}' is missing (limit {vcfg['max_missing_ratio']:.0%}).")
    elif missing_ratio > 0:
        rep.warnings.append(f"{missing_ratio:.2%} of '{target}' is missing and will be cleaned.")
    if series.dropna().nunique() <= 1:
        rep.errors.append(f"'{target}' is constant, so anomalies cannot be detected.")

    duplicates = int(df.index.duplicated().sum())
    if duplicates:
        rep.warnings.append(f"{duplicates} duplicate timestamps found (first value kept).")
    if not df.index.is_monotonic_increasing:
        rep.warnings.append("Timestamps are not sorted; they will be sorted.")
    if meta.get("coerced_values", 0):
        rep.warnings.append(f"{meta['coerced_values']} non-numeric values were converted to missing.")

    negatives = int((df.select_dtypes("number").lt(0)).to_numpy().sum())
    if negatives:
        rep.warnings.append(f"{negatives} negative readings found; they will be treated as missing.")

    steps = df.index.sort_values().to_series().diff().dropna()
    median_step = steps.median() if len(steps) else pd.NaT
    target_step = pd.Timedelta(pd.tseries.frequencies.to_offset(cfg["transform"]["resample_rule"]))
    if pd.notna(median_step) and median_step > target_step:
        rep.errors.append(
            f"Data are sampled every {median_step}, which is coarser than the analysis "
            f"frequency ({target_step}). Provide hourly or finer data."
        )

    rep.stats = {
        "rows": len(df),
        "start": df.index.min(),
        "end": df.index.max(),
        "median_step": median_step,
        "missing_per_column": df.isna().sum().to_dict(),
        "target_missing_ratio": missing_ratio,
        "duplicates": duplicates,
        "negatives": negatives,
    }
    log.info("Validation: %d errors, %d warnings", len(rep.errors), len(rep.warnings))
    return rep


def ensure_valid(report: ValidationReport) -> None:
    """Raise :class:`DataValidationError` if the report contains blocking errors."""
    if not report.ok:
        raise DataValidationError(" ".join(report.errors))
