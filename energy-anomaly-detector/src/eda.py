"""Steps 4-5 of the workflow - EXPLORE and VISUALIZE.

Every plot function returns a matplotlib ``Figure`` so it can be shown in Streamlit or
saved to disk by the command-line tool.
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless backend: works in servers, tests and CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def describe_data(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics (count, mean, std, quartiles) for every numeric column."""
    return df.describe().T.round(3)


def plot_missing(df: pd.DataFrame) -> plt.Figure:
    """Bar chart of the share of missing values per column."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ratio = df.isna().mean().mul(100)
    sns.barplot(x=ratio.values, y=ratio.index, ax=ax, color="#4C78A8")
    ax.set_xlabel("Missing values (%)")
    ax.set_ylabel("")
    ax.set_title("Missing data per column (before cleaning)")
    fig.tight_layout()
    return fig


def plot_distribution(hourly: pd.DataFrame, target: str) -> plt.Figure:
    """Histogram of the monitored quantity."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    sns.histplot(hourly[target], bins=60, kde=True, ax=ax, color="#4C78A8")
    ax.set_xlabel(target)
    ax.set_title(f"Distribution of hourly {target}")
    fig.tight_layout()
    return fig


def plot_daily_profile(hourly: pd.DataFrame, target: str) -> plt.Figure:
    """Average consumption by hour of day, weekday vs weekend."""
    data = pd.DataFrame(
        {
            "hour": hourly.index.hour,
            "type": np.where(hourly.index.dayofweek >= 5, "Weekend", "Weekday"),
            target: hourly[target].to_numpy(),
        }
    )
    fig, ax = plt.subplots(figsize=(7, 3.2))
    sns.lineplot(data=data, x="hour", y=target, hue="type", errorbar="sd", ax=ax)
    ax.set_title("Typical daily profile (mean +/- std)")
    ax.set_xticks(range(0, 24, 3))
    fig.tight_layout()
    return fig


def plot_heatmap(hourly: pd.DataFrame, target: str) -> plt.Figure:
    """Mean consumption for each weekday/hour combination."""
    pivot = (
        pd.DataFrame(
            {"day": hourly.index.dayofweek, "hour": hourly.index.hour, "v": hourly[target].to_numpy()}
        )
        .pivot_table(index="day", columns="hour", values="v", aggfunc="mean")
        .reindex(range(7))
    )
    pivot.index = _DAYS
    fig, ax = plt.subplots(figsize=(8, 3.2))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, cbar_kws={"label": target})
    ax.set_title("Average consumption by weekday and hour")
    ax.set_xlabel("Hour of day")
    fig.tight_layout()
    return fig


def plot_correlation(hourly: pd.DataFrame) -> plt.Figure:
    """Correlation matrix of the numeric columns."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(hourly.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation between measurements")
    fig.tight_layout()
    return fig


def plot_anomalies(
    features: pd.DataFrame, flags: pd.DataFrame, target: str, max_points: int = 20000
) -> plt.Figure:
    """Time series with detected anomalies highlighted in red."""
    series = features["value"]
    flagged = series[flags["is_anomaly"]]
    if len(series) > max_points:  # keep the drawing fast on multi-year data
        series = series.iloc[:: int(np.ceil(len(series) / max_points))]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(series.index, series.values, color="#4C78A8", linewidth=0.6, label="hourly consumption")
    ax.scatter(flagged.index, flagged.values, color="#E45756", s=14, zorder=3, label=f"anomaly ({len(flagged)})")
    ax.set_ylabel(target)
    ax.set_title("Detected unusual consumption")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_metrics(per_run: pd.DataFrame) -> plt.Figure:
    """Grouped bars comparing the detectors on precision, recall, F1 and ROC-AUC."""
    long = per_run.melt(
        id_vars=["method", "run"], value_vars=["precision", "recall", "f1", "roc_auc"], var_name="metric"
    )
    fig, ax = plt.subplots(figsize=(7, 3.4))
    sns.barplot(data=long, x="metric", y="value", hue="method", errorbar="sd", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Detector comparison on injected anomalies")
    fig.tight_layout()
    return fig


def all_exploration_figures(hourly: pd.DataFrame, raw: pd.DataFrame, target: str) -> dict[str, Any]:
    """Return every exploration figure keyed by name (used by the CLI exporter)."""
    return {
        "missing": plot_missing(raw),
        "distribution": plot_distribution(hourly, target),
        "daily_profile": plot_daily_profile(hourly, target),
        "heatmap": plot_heatmap(hourly, target),
        "correlation": plot_correlation(hourly),
    }
