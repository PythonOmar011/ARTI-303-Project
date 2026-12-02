"""End-to-end workflow:  Load -> Validate -> Clean -> Explore -> Visualize ->
Transform -> (AI) -> Export -> Summary.

The Streamlit app and the command-line tool both call :func:`run_pipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import IO, Any

import pandas as pd

from src.cleaning import clean_data, resample_data
from src.data_loader import load_data
from src.eda import describe_data
from src.evaluate import EvaluationResult, evaluate_detectors
from src.features import build_features
from src.logger import get_logger
from src.model import AnomalyDetector, describe_anomalies, zscore_baseline
from src.validation import ValidationReport, ensure_valid, validate_dataframe

log = get_logger("pipeline")


@dataclass
class PipelineResult:
    """Everything produced by one run, used by the UI and the exporter."""

    target: str
    load_meta: dict[str, Any]
    validation: ValidationReport
    cleaning_report: dict[str, Any]
    raw: pd.DataFrame
    cleaned: pd.DataFrame
    hourly: pd.DataFrame
    features: pd.DataFrame
    flags: pd.DataFrame
    baseline_flags: pd.DataFrame
    anomalies: pd.DataFrame
    statistics: pd.DataFrame
    evaluation: EvaluationResult | None = None
    summary: dict[str, Any] = field(default_factory=dict)


def build_summary(res: PipelineResult) -> dict[str, Any]:
    """Step 8 - SUMMARY: key numbers describing the run (JSON-serialisable)."""
    n_hours = len(res.hourly)
    n_flagged = int(res.flags["is_anomaly"].sum())
    summary: dict[str, Any] = {
        "source": res.load_meta["source_name"],
        "target": res.target,
        "period_start": str(res.hourly.index.min()),
        "period_end": str(res.hourly.index.max()),
        "rows_loaded": res.load_meta["rows_loaded"],
        "rows_after_cleaning": res.cleaning_report["rows_after"],
        "hours_analysed": n_hours,
        "values_interpolated": res.cleaning_report["values_interpolated"],
        "anomalies_flagged": n_flagged,
        "anomaly_rate_percent": round(100 * n_flagged / max(n_hours, 1), 3),
        "zscore_baseline_flagged": int(res.baseline_flags["is_anomaly"].sum()),
        "spikes": int((res.anomalies["direction"] == "spike").sum()) if n_flagged else 0,
        "drops": int((res.anomalies["direction"] == "drop").sum()) if n_flagged else 0,
        "warnings": res.validation.warnings,
    }
    if res.evaluation is not None:
        summary["evaluation"] = res.evaluation.summary.to_dict(orient="records")
    return summary


def run_pipeline(
    df: pd.DataFrame,
    meta: dict[str, Any],
    cfg: dict[str, Any],
    target: str | None = None,
) -> PipelineResult:
    """Run validation, cleaning, transformation, detection and evaluation.

    Args:
        df: Output of :func:`src.data_loader.load_data`.
        meta: Loader metadata.
        cfg: Project configuration.
        target: Column to monitor (defaults to ``cfg['data']['target_column']``).

    Returns:
        A populated :class:`PipelineResult`.

    Raises:
        DataValidationError: if the data fail a blocking validation check.
        ModelError: if the detector cannot be trained.
    """
    target = target or cfg["data"]["target_column"]
    log.info("Pipeline started (target=%s)", target)

    report = validate_dataframe(df, cfg, target, meta)
    ensure_valid(report)

    cleaned, cleaning_report = clean_data(df, cfg, target)
    hourly = resample_data(cleaned, cfg, target)
    features = build_features(hourly, cfg, target)

    detector = AnomalyDetector(cfg)
    flags = detector.fit_predict(features)
    baseline = zscore_baseline(features, cfg["model"]["zscore_threshold"])
    anomalies = describe_anomalies(features, flags)

    evaluation = None
    if cfg["evaluation"]["enabled"]:
        evaluation = evaluate_detectors(hourly, cfg, target)

    result = PipelineResult(
        target=target,
        load_meta=meta,
        validation=report,
        cleaning_report=cleaning_report,
        raw=df,
        cleaned=cleaned,
        hourly=hourly,
        features=features,
        flags=flags,
        baseline_flags=baseline,
        anomalies=anomalies,
        statistics=describe_data(hourly),
        evaluation=evaluation,
    )
    result.summary = build_summary(result)
    log.info("Pipeline finished: %d anomalies in %d hours", result.summary["anomalies_flagged"], len(hourly))
    return result


def run_from_source(
    source: str | IO, cfg: dict[str, Any], target: str | None = None, nrows: int | None = None
) -> PipelineResult:
    """Load ``source`` and run the full pipeline (convenience for CLI and tests)."""
    df, meta = load_data(source, cfg, nrows=nrows)
    return run_pipeline(df, meta, cfg, target)
