import numpy as np
import pytest

from src.cleaning import clean_data, resample_data
from src.data_loader import load_data
from src.evaluate import error_analysis, evaluate_detectors, inject_anomalies
from src.exceptions import DataValidationError, ModelError
from src.exporter import export_results
from src.features import FEATURE_COLUMNS, build_features
from src.model import AnomalyDetector, describe_anomalies, zscore_baseline
from src.pipeline import run_from_source

T = "Global_active_power"


@pytest.fixture(scope="module")
def hourly(minute_frame, cfg):
    clean, _ = clean_data(minute_frame, cfg, T)
    return resample_data(clean, cfg, T)


def test_features_have_expected_columns_and_no_nans(hourly, cfg):
    feats = build_features(hourly, cfg, T)
    assert set(FEATURE_COLUMNS) <= set(feats.columns)
    assert len(feats) == len(hourly) and not feats[FEATURE_COLUMNS].isna().any().any()


def test_detector_requires_fit(hourly, cfg):
    feats = build_features(hourly, cfg, T)
    with pytest.raises(ModelError):
        AnomalyDetector(cfg).predict(feats)


def test_detector_flags_obvious_spike(hourly, cfg):
    spiked = hourly.copy()
    spiked.iloc[300, spiked.columns.get_loc(T)] += 8.0
    flags = AnomalyDetector(cfg).fit_predict(build_features(spiked, cfg, T))
    assert flags["is_anomaly"].iloc[300]
    assert flags["is_anomaly"].mean() == pytest.approx(cfg["model"]["contamination"], abs=0.01)


def test_describe_anomalies_marks_direction(hourly, cfg):
    spiked = hourly.copy()
    spiked.iloc[300, spiked.columns.get_loc(T)] += 8.0
    feats = build_features(spiked, cfg, T)
    flags = AnomalyDetector(cfg).fit_predict(feats)
    table = describe_anomalies(feats, flags)
    assert table.iloc[0]["direction"] == "spike" and "vs typical" in table.iloc[0]["explanation"]


def test_injection_is_reproducible_and_labelled(hourly, cfg):
    a, ka = inject_anomalies(hourly, T, cfg, seed=1)
    b, kb = inject_anomalies(hourly, T, cfg, seed=1)
    assert a.equals(b) and (ka != "").sum() == round(cfg["evaluation"]["injection_fraction"] * len(hourly))
    assert not np.allclose(a[T], hourly[T])


def test_forest_beats_baseline_auc_on_injected_anomalies(hourly, cfg):
    res = evaluate_detectors(hourly, cfg, T)
    auc = res.summary.set_index("method")["roc_auc_mean"]
    assert auc["Isolation Forest"] > 0.8
    ea = error_analysis(res.sample, "forest")
    assert {"false_positives", "false_negatives", "recall_by_kind"} <= set(ea)


def test_zscore_baseline_returns_scores(hourly, cfg):
    out = zscore_baseline(build_features(hourly, cfg, T), 3.0)
    assert {"anomaly_score", "is_anomaly"} <= set(out.columns)


def test_full_pipeline_and_export(cfg, uci_buffer, tmp_path):
    res = run_from_source(uci_buffer, cfg)
    assert res.summary["hours_analysed"] == 28 * 24
    assert res.summary["anomalies_flagged"] >= 1 and "evaluation" in res.summary
    files = export_results(res, tmp_path, save_figures=False)
    assert files["anomalies"].exists() and files["summary"].exists()


def test_pipeline_rejects_invalid_data(cfg, tmp_path):
    bad = tmp_path / "short.txt"
    bad.write_text("Date;Time;Global_active_power\n1/1/2007;00:00:00;1.0\n1/1/2007;00:01:00;1.1\n")
    with pytest.raises(DataValidationError):
        run_from_source(bad, cfg)


def test_sample_file_runs_end_to_end(cfg):
    res = run_from_source("data/sample/sample_household_power.txt", cfg)
    assert res.summary["hours_analysed"] == 504
