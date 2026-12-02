"""Step 7 of the workflow - EXPORT results to disk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from src.eda import all_exploration_figures, plot_anomalies, plot_metrics
from src.exceptions import EnergyAnomalyError
from src.logger import get_logger
from src.pipeline import PipelineResult

log = get_logger("exporter")


def export_results(result: PipelineResult, out_dir: str | Path, save_figures: bool = True) -> dict[str, Path]:
    """Write cleaned data, anomalies, summary and (optionally) figures.

    Args:
        result: Output of the pipeline.
        out_dir: Destination folder (created if needed).
        save_figures: Also save PNG figures.

    Returns:
        Mapping from artefact name to the file written.

    Raises:
        EnergyAnomalyError: if the folder cannot be written.
    """
    out = Path(out_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {
            "cleaned_hourly": out / "cleaned_hourly.csv",
            "anomalies": out / "anomalies.csv",
            "summary": out / "summary.json",
        }
        result.hourly.to_csv(files["cleaned_hourly"])
        result.anomalies.to_csv(files["anomalies"])
        files["summary"].write_text(json.dumps(result.summary, indent=2, default=str), encoding="utf-8")

        if result.evaluation is not None:
            files["evaluation"] = out / "evaluation_metrics.csv"
            result.evaluation.per_run.to_csv(files["evaluation"], index=False)

        if save_figures:
            figs = all_exploration_figures(result.hourly, result.raw, result.target)
            figs["anomalies"] = plot_anomalies(result.features, result.flags, result.target)
            if result.evaluation is not None:
                figs["metrics"] = plot_metrics(result.evaluation.per_run)
            for name, fig in figs.items():
                path = out / f"fig_{name}.png"
                fig.savefig(path, dpi=130)
                plt.close(fig)
                files[f"fig_{name}"] = path
    except OSError as exc:
        raise EnergyAnomalyError(f"Could not write results to '{out}': {exc}") from exc
    log.info("Exported %d files to %s", len(files), out)
    return files


def summary_to_markdown(summary: dict[str, Any]) -> str:
    """Render the run summary as a short Markdown report."""
    lines = [
        "# Energy anomaly report",
        f"- Source: **{summary['source']}** (target: `{summary['target']}`)",
        f"- Period: {summary['period_start']} -> {summary['period_end']}",
        f"- Hours analysed: {summary['hours_analysed']:,}",
        f"- Anomalies flagged: **{summary['anomalies_flagged']}** "
        f"({summary['anomaly_rate_percent']}%) - {summary['spikes']} spikes, {summary['drops']} drops",
    ]
    return "\n".join(lines)
