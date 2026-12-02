"""AI evaluation.

The dataset has no ground-truth anomalies, so we create them: known spikes and drops are
injected into the real series and we measure how many each detector recovers. The
experiment is repeated with different random seeds and reported as mean +/- std.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.features import build_features
from src.logger import get_logger
from src.model import AnomalyDetector, zscore_baseline

log = get_logger("evaluate")


@dataclass
class EvaluationResult:
    """Results of the injected-anomaly experiment."""

    per_run: pd.DataFrame
    summary: pd.DataFrame
    sample: pd.DataFrame  # one run, row per hour, for error analysis


def inject_anomalies(
    hourly: pd.DataFrame, target: str, cfg: dict[str, Any], seed: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Inject synthetic spikes and drops into the target column.

    * **Spike** (appliance left on, fault, theft): in ``additive`` mode a constant extra
      load of ``U(spike_range) x mean consumption`` is added, because an appliance draws
      the same power whether the house is busy or idle; in ``multiplicative`` mode the
      reading is multiplied by ``U(spike_range)``.
    * **Drop** (outage, faulty meter): the reading is multiplied by ``drop_factor``. Only
      hours above the median are used, since lowering an already-low hour is not an
      observable anomaly.

    Returns:
        ``(modified_hourly, kind)`` where ``kind`` is ``"spike"``, ``"drop"`` or ``""``.
    """
    ecfg = cfg["evaluation"]
    rng = np.random.default_rng(seed)
    out = hourly.copy()
    values = out[target].to_numpy(dtype=float).copy()
    n = len(values)
    n_inject = max(1, int(round(ecfg["injection_fraction"] * n)))
    positions = rng.choice(n, size=n_inject, replace=False)
    median, mean = np.nanmedian(values), np.nanmean(values)
    low, high = ecfg["spike_range"]
    additive = ecfg.get("spike_mode", "additive") == "additive"

    kind = np.array([""] * n, dtype=object)
    for pos in positions:
        make_drop = rng.random() < 0.5 and values[pos] > median
        if make_drop:
            values[pos] *= ecfg["drop_factor"]
            kind[pos] = "drop"
        else:
            factor = rng.uniform(low, high)
            values[pos] = values[pos] + factor * mean if additive else values[pos] * factor
            kind[pos] = "spike"
    out[target] = values
    return out, pd.Series(kind, index=out.index, name="kind")


def _scores(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score) if 0 < y_true.sum() < len(y_true) else np.nan,
    }


def evaluate_detectors(hourly: pd.DataFrame, cfg: dict[str, Any], target: str) -> EvaluationResult:
    """Compare Isolation Forest with the z-score baseline on injected anomalies.

    Args:
        hourly: Cleaned hourly data (real readings).
        cfg: Project configuration.
        target: Monitored column.

    Returns:
        :class:`EvaluationResult` with per-run metrics, a mean/std summary and one
        annotated run for error analysis.
    """
    ecfg = cfg["evaluation"]
    rows: list[dict[str, Any]] = []
    sample = pd.DataFrame()

    for run in range(int(ecfg["n_runs"])):
        seed = int(ecfg["seed"]) + run
        injected, kind = inject_anomalies(hourly, target, cfg, seed)
        truth = (kind != "").to_numpy()
        feats = build_features(injected, cfg, target)

        forest = AnomalyDetector(cfg).fit_predict(feats)
        baseline = zscore_baseline(feats, cfg["model"]["zscore_threshold"])
        for name, res in (("Isolation Forest", forest), ("Rolling z-score", baseline)):
            metrics = _scores(truth, res["is_anomaly"].to_numpy(), res["anomaly_score"].to_numpy())
            rows.append(
                {"run": run + 1, "method": name, **metrics,
                 "injected": int(truth.sum()), "flagged": int(res["is_anomaly"].sum())}
            )
        if run == 0:
            sample = feats[["value", "profile_median"]].copy()
            sample["kind"] = kind
            sample["truth"] = truth
            sample["forest_flag"] = forest["is_anomaly"]
            sample["forest_score"] = forest["anomaly_score"]
            sample["zscore_flag"] = baseline["is_anomaly"]
            sample["zscore_score"] = baseline["anomaly_score"]

    per_run = pd.DataFrame(rows)
    metric_cols = ["precision", "recall", "f1", "roc_auc"]
    summary = per_run.groupby("method")[metric_cols].agg(["mean", "std"]).round(3)
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    log.info("Evaluation summary:\n%s", summary)
    return EvaluationResult(per_run=per_run, summary=summary.reset_index(), sample=sample)


def error_analysis(sample: pd.DataFrame, method: str = "forest", top_n: int = 10) -> dict[str, Any]:
    """Qualitative error analysis for one annotated run.

    Args:
        sample: ``EvaluationResult.sample``.
        method: ``"forest"`` or ``"zscore"``.
        top_n: Rows to keep in each table.

    Returns:
        Dict with ``false_positives`` and ``false_negatives`` tables and
        ``recall_by_kind`` (how well spikes and drops were recovered).
    """
    flag = sample[f"{method}_flag"]
    score = sample[f"{method}_score"]
    false_pos = sample[flag & ~sample["truth"]].sort_values(f"{method}_score", ascending=False).head(top_n)
    false_neg = sample[~flag & sample["truth"]].sort_values("value").head(top_n)
    injected = sample[sample["truth"]]
    recall_by_kind = injected.groupby("kind")[f"{method}_flag"].mean().round(3).to_dict()
    return {
        "false_positives": false_pos[["value", "profile_median", f"{method}_score"]],
        "false_negatives": false_neg[["value", "profile_median", "kind", f"{method}_score"]],
        "recall_by_kind": recall_by_kind,
        "n_false_positives": int((flag & ~sample["truth"]).sum()),
        "n_false_negatives": int((~flag & sample["truth"]).sum()),
    }
