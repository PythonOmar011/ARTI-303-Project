"""Step 1 of the workflow - LOAD.

Reads a UCI-style ``Date;Time;...`` text file *or* a generic CSV with a single
``datetime`` column and returns a numeric DataFrame indexed by timestamp.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import IO, Any

import pandas as pd

from src.exceptions import DataLoadError
from src.logger import get_logger

log = get_logger("loader")

_SEPARATORS = [";", ",", "\t", "|"]
_SINGLE_DATETIME_NAMES = ["datetime", "timestamp", "date_time", "time", "date"]


def _sniff_separator(header: str, default: str) -> str:
    """Pick the separator that occurs most often in the header line."""
    counts = {sep: header.count(sep) for sep in _SEPARATORS}
    best = max(counts, key=counts.get)  # type: ignore[arg-type]
    return best if counts[best] > 0 else default


def _read_header(source: str | Path | IO) -> str:
    """Return the first line of ``source`` without consuming a file object."""
    if isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8", errors="replace") as handle:
            return handle.readline()
    position = source.tell() if hasattr(source, "tell") else 0
    chunk = source.read(4096)
    if hasattr(source, "seek"):
        source.seek(position)
    text = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else str(chunk)
    return text.splitlines()[0] if text else ""


def _parse_datetimes(text: pd.Series, fmt: str) -> pd.Series:
    """Parse timestamps: configured format, then ISO-8601, then flexible day-first."""
    parsed = pd.to_datetime(text, format=fmt, errors="coerce")
    if parsed.notna().mean() >= 0.5:
        return parsed
    log.warning("Configured datetime format %r matched few rows; trying ISO-8601", fmt)
    parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    if parsed.notna().mean() >= 0.5:
        return parsed
    log.warning("ISO-8601 parsing failed too; trying flexible day-first parsing")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(text, format="mixed", dayfirst=True, errors="coerce")


def _build_datetime(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """Find the timestamp column(s), parse them and drop the source columns."""
    lookup = {str(col).strip().lower(): col for col in df.columns}
    wanted = [str(c).lower() for c in cfg["data"]["datetime_columns"]]

    if len(wanted) == 2 and all(name in lookup for name in wanted):
        date_col, time_col = lookup[wanted[0]], lookup[wanted[1]]
        text = df[date_col].astype(str) + " " + df[time_col].astype(str)
        df = df.drop(columns=[date_col, time_col])
    else:
        single = next((n for n in _SINGLE_DATETIME_NAMES if n in lookup), None)
        if single is None:
            raise DataLoadError(
                "No timestamp column found. Expected 'Date' + 'Time' columns or one column "
                f"named one of {_SINGLE_DATETIME_NAMES}. Found columns: {list(df.columns)}"
            )
        text = df[lookup[single]].astype(str)
        df = df.drop(columns=[lookup[single]])
    return df, _parse_datetimes(text, cfg["data"]["datetime_format"])


def load_data(
    source: str | Path | IO,
    cfg: dict[str, Any],
    nrows: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a power-consumption file.

    Args:
        source: Path or file-like object (e.g. a Streamlit upload).
        cfg: Project configuration.
        nrows: Optional row limit, useful for quick experiments.

    Returns:
        ``(df, meta)`` where ``df`` has a ``DatetimeIndex`` named ``datetime`` and only
        numeric columns, and ``meta`` records what happened during loading.

    Raises:
        DataLoadError: if the file is missing, empty, unreadable or has no timestamps.
    """
    name = Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "upload")
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise DataLoadError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise DataLoadError(f"File is empty: {path}")

    try:
        sep = _sniff_separator(_read_header(source), cfg["data"]["sep"])
        raw = pd.read_csv(
            source,
            sep=sep,
            na_values=cfg["data"]["na_values"],
            low_memory=False,
            nrows=nrows,
        )
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("The file contains no data.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"The file could not be parsed as delimited text: {exc}") from exc
    except OSError as exc:
        raise DataLoadError(f"Could not read the file: {exc}") from exc

    raw.columns = [str(c).strip() for c in raw.columns]
    n_raw = len(raw)
    if n_raw == 0:
        raise DataLoadError("The file has a header but no data rows.")

    df, timestamps = _build_datetime(raw, cfg)
    bad_datetime = int(timestamps.isna().sum())
    df = df.loc[timestamps.notna()].copy()
    df.index = pd.DatetimeIndex(timestamps[timestamps.notna()], name="datetime")

    coerced, dropped = 0, []
    for col in list(df.columns):
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        before = int(df[col].isna().sum())
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == 0:
            dropped.append(col)
            df = df.drop(columns=col)
            continue
        coerced += int(numeric.isna().sum()) - before
        df[col] = numeric
    if dropped:
        log.warning("Dropped non-numeric columns: %s", dropped)
    if df.empty or len(df.columns) == 0:
        raise DataLoadError("No usable numeric columns or valid timestamps were found.")

    meta = {
        "source_name": name,
        "separator": sep,
        "rows_raw": n_raw,
        "rows_loaded": len(df),
        "bad_datetime_rows": bad_datetime,
        "coerced_values": coerced,
        "dropped_columns": dropped,
        "columns": list(df.columns),
    }
    log.info("Loaded %s: %d rows, %d columns (%d bad timestamps)", name, len(df), df.shape[1], bad_datetime)
    return df, meta
