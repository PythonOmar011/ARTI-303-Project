"""Step 3 (CLEAN) and step 6 (TRANSFORM, part 1: resampling) of the workflow."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.logger import get_logger

log = get_logger("cleaning")


def fill_short_gaps(series: pd.Series, max_steps: int) -> tuple[pd.Series, int]:
    """Linearly interpolate only the gaps that are at most ``max_steps`` long.

    Long outages stay missing: inventing days of consumption would create fake data.

    Returns:
        The filled series and the number of values that were filled.
    """
    missing = series.isna()
    if not missing.any():
        return series, 0
    run_id = (missing != missing.shift()).cumsum()
    run_length = missing.groupby(run_id).transform("sum")
    fillable = missing & (run_length <= max_steps)
    interpolated = series.interpolate(method="time", limit_area="inside")
    filled = series.where(~fillable, interpolated)
    return filled, int((fillable & interpolated.notna()).sum())


def clean_data(df: pd.DataFrame, cfg: dict[str, Any], target: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw readings.

    Steps: sort by time, remove duplicate timestamps, mark negative readings as missing,
    interpolate short gaps and drop rows where the target is still missing.

    Args:
        df: Loaded data with a ``DatetimeIndex``.
        cfg: Project configuration.
        target: Column that will be monitored.

    Returns:
        ``(clean_df, report)`` where ``report`` counts every change made.
    """
    out = df.sort_index()
    report: dict[str, Any] = {"rows_before": len(out)}

    dup_mask = out.index.duplicated(keep="first")
    report["duplicates_removed"] = int(dup_mask.sum())
    out = out.loc[~dup_mask]

    neg_cols = [c for c in cfg["cleaning"]["non_negative_columns"] if c in out.columns]
    negatives = 0
    for col in neg_cols:
        mask = out[col] < 0
        negatives += int(mask.sum())
        out.loc[mask, col] = np.nan
    report["negatives_set_missing"] = negatives

    step = out.index.to_series().diff().median()
    step = step if pd.notna(step) and step > pd.Timedelta(0) else pd.Timedelta(1, unit="min")
    max_steps = max(1, int(pd.Timedelta(cfg["cleaning"]["max_gap_fill"]) / step))
    report["max_gap_steps"] = max_steps

    filled_total = 0
    for col in out.columns:
        out[col], n_filled = fill_short_gaps(out[col], max_steps)
        filled_total += n_filled
    report["values_interpolated"] = filled_total

    still_missing = out[target].isna()
    report["rows_dropped_target_missing"] = int(still_missing.sum())
    out = out.loc[~still_missing]
    report["rows_after"] = len(out)
    log.info("Cleaning report: %s", report)
    return out, report


def resample_data(df: pd.DataFrame, cfg: dict[str, Any], target: str) -> pd.DataFrame:
    """Aggregate to the analysis frequency (hourly by default).

    Energy sub-meters are summed (Wh); power, voltage and current are averaged.
    Periods with no valid target reading are removed.
    """
    rule = cfg["transform"]["resample_rule"]
    sum_cols = [c for c in cfg["transform"]["sum_columns"] if c in df.columns]
    mean_cols = [c for c in df.columns if c not in sum_cols]
    parts = [df[mean_cols].resample(rule).mean()]
    if sum_cols:
        parts.append(df[sum_cols].resample(rule).sum(min_count=1))
    hourly = pd.concat(parts, axis=1)[list(df.columns)]
    hourly = hourly.dropna(subset=[target])
    log.info("Resampled to %s: %d -> %d rows", rule, len(df), len(hourly))
    return hourly
