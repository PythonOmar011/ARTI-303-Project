"""Streamlit interface for the Energy Anomaly Detector.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import copy
import io
import json
import matplotlib.pyplot as plt
import streamlit as st

from src.config import load_config, resolve_path
from src.data_loader import load_data
from src.eda import (
    plot_anomalies,
    plot_correlation,
    plot_daily_profile,
    plot_distribution,
    plot_heatmap,
    plot_metrics,
    plot_missing,
)
from src.evaluate import error_analysis
from src.exceptions import EnergyAnomalyError
from src.logger import get_logger, setup_logging
from src.pipeline import run_pipeline

st.set_page_config(page_title="Energy Anomaly Detector", page_icon="⚡", layout="wide")


@st.cache_resource
def get_config() -> dict:
    """Load configuration and start logging once per server process."""
    cfg = load_config("config.yaml")
    setup_logging(str(resolve_path(cfg["output"]["log_file"])), cfg["output"]["log_level"])
    return cfg


@st.cache_data(show_spinner="Reading and parsing the file...")
def cached_load(data: bytes, name: str, cfg: dict):
    """Parse uploaded bytes once; Streamlit reruns reuse the result."""
    buffer = io.BytesIO(data)
    buffer.name = name
    return load_data(buffer, cfg)


def show(fig) -> None:
    """Render a matplotlib figure and free its memory."""
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    log = get_logger("app")
    cfg = get_config()

    st.title("⚡ Energy Anomaly Detector")
    st.caption(
        "Upload household electricity readings and the app flags hours of unusual "
        "consumption using an Isolation Forest, compared with a simple z-score baseline."
    )

    # ------------------------------------------------------------------ sidebar
    with st.sidebar:
        st.header("1. Data")
        source = st.radio("Source", ["Upload a file", "Use bundled sample"], key="source")
        upload = None
        if source == "Upload a file":
            upload = st.file_uploader("Power-consumption file", type=["txt", "csv"])
        st.header("2. Detector settings")
        contamination = st.slider(
            "Expected share of unusual hours", 0.001, 0.05, float(cfg["model"]["contamination"]), 0.001,
            help="Higher = more hours are flagged.",
        )
        z_threshold = st.slider("Z-score baseline threshold", 2.0, 5.0, float(cfg["model"]["zscore_threshold"]), 0.1)
        run_eval = st.checkbox("Evaluate with injected anomalies", value=bool(cfg["evaluation"]["enabled"]))

    # --------------------------------------------------------------- load step
    try:
        if source == "Use bundled sample":
            sample = resolve_path(cfg["data"]["sample_path"])
            if not sample.is_file():
                st.error(f"Sample file not found at '{sample}'.")
                st.stop()
            df, meta = cached_load(sample.read_bytes(), sample.name, cfg)
        elif upload is not None:
            df, meta = cached_load(upload.getvalue(), upload.name, cfg)
        else:
            st.info("Upload a `.txt` or `.csv` file in the sidebar, or choose the bundled sample.")
            with st.expander("Expected file format"):
                st.markdown(
                    "* UCI layout: `Date;Time;Global_active_power;...` (day/month/year, `?` = missing)\n"
                    "* or a CSV with one `datetime` column and a numeric consumption column\n"
                    "* at least hourly readings, at least 200 rows"
                )
            st.stop()
    except EnergyAnomalyError as exc:
        st.error(f"❌ {exc}")
        log.warning("Load failed: %s", exc)
        st.stop()
    except Exception as exc:  # last-resort guard so users never see a stack trace
        log.exception("Unexpected load error")
        st.error(f"Unexpected problem while reading the file: {exc}")
        st.stop()

    numeric_cols = list(df.columns)
    default_idx = numeric_cols.index(cfg["data"]["target_column"]) if cfg["data"]["target_column"] in numeric_cols else 0
    with st.sidebar:
        target = st.selectbox("Column to monitor", numeric_cols, index=default_idx)
        run = st.button("▶ Run analysis", type="primary")

    st.subheader("Loaded data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{meta['rows_loaded']:,}")
    c2.metric("Columns", len(numeric_cols))
    c3.metric("Unparsable timestamps", meta["bad_datetime_rows"])
    st.dataframe(df.head(10))

    # ---------------------------------------------------------------- run step
    if run:
        run_cfg = copy.deepcopy(cfg)
        run_cfg["model"]["contamination"] = contamination
        run_cfg["model"]["zscore_threshold"] = z_threshold
        run_cfg["evaluation"]["enabled"] = run_eval
        try:
            with st.spinner("Cleaning, engineering features and detecting anomalies..."):
                st.session_state["result"] = run_pipeline(df, meta, run_cfg, target)
                st.session_state["result_key"] = (
                    meta["source_name"], meta["rows_loaded"], target, contamination, z_threshold, run_eval
                )
        except EnergyAnomalyError as exc:
            st.session_state.pop("result", None)
            st.error(f"❌ {exc}")
            log.warning("Pipeline failed: %s", exc)
        except Exception as exc:
            st.session_state.pop("result", None)
            log.exception("Unexpected pipeline error")
            st.error(f"Unexpected error during analysis: {exc}")

    result = st.session_state.get("result")
    current_key = (meta["source_name"], meta["rows_loaded"], target, contamination, z_threshold, run_eval)
    if st.session_state.get("result_key") != current_key:
        result = None  # file, column or settings changed since the last run
    if result is None:
        st.info("Choose your settings and press **Run analysis**.")
        st.stop()

    # ----------------------------------------------------------------- results
    tab_sum, tab_quality, tab_explore, tab_anom, tab_eval, tab_help = st.tabs(
        ["Summary", "Data quality", "Explore", "Anomalies", "AI evaluation", "Help & limits"]
    )
    s = result.summary

    with tab_sum:
        a, b, c, d = st.columns(4)
        a.metric("Hours analysed", f"{s['hours_analysed']:,}")
        b.metric("Anomalies flagged", s["anomalies_flagged"], f"{s['anomaly_rate_percent']}% of hours", delta_color="off")
        c.metric("Spikes / drops", f"{s['spikes']} / {s['drops']}")
        d.metric("Z-score baseline flags", s["zscore_baseline_flagged"])
        st.write(f"Period: **{s['period_start']}** → **{s['period_end']}**")
        show(plot_anomalies(result.features, result.flags, result.target))
        st.download_button("⬇ Download summary (JSON)", data=json.dumps(s, indent=2, default=str),
                           file_name="summary.json", mime="application/json")

    with tab_quality:
        for msg in result.validation.warnings:
            st.warning(msg)
        if not result.validation.warnings:
            st.success("No data-quality warnings.")
        st.write("**Cleaning report**")
        st.json(result.cleaning_report)
        show(plot_missing(result.raw))

    with tab_explore:
        st.dataframe(result.statistics)
        left, right = st.columns(2)
        with left:
            show(plot_distribution(result.hourly, result.target))
            show(plot_heatmap(result.hourly, result.target))
        with right:
            show(plot_daily_profile(result.hourly, result.target))
            show(plot_correlation(result.hourly))

    with tab_anom:
        if result.anomalies.empty:
            st.success("No unusual hours detected with the current settings.")
        else:
            top = st.slider("Rows to show", 5, min(200, len(result.anomalies)), min(25, len(result.anomalies)))
            st.dataframe(result.anomalies.head(top))
            st.download_button("⬇ Download all anomalies (CSV)", data=result.anomalies.to_csv().encode("utf-8"),
                               file_name="anomalies.csv", mime="text/csv")

    with tab_eval:
        ev = result.evaluation
        if ev is None:
            st.info("Evaluation was switched off in the sidebar.")
        else:
            st.write(
                "Known spikes and drops are injected into the real data; we then measure how "
                "many each detector finds. Values are mean/std over repeated runs."
            )
            st.dataframe(ev.summary)
            show(plot_metrics(ev.per_run))
            method = st.radio("Error analysis for", ["forest", "zscore"], horizontal=True,
                              format_func=lambda m: "Isolation Forest" if m == "forest" else "Z-score baseline")
            ea = error_analysis(ev.sample, method)
            st.write(f"Recall by anomaly type: {ea['recall_by_kind']} — "
                     f"false positives: {ea['n_false_positives']}, missed anomalies: {ea['n_false_negatives']}")
            st.write("**Most confident false alarms** (flagged but not injected — often genuine unusual hours)")
            st.dataframe(ea["false_positives"])
            st.write("**Missed anomalies** (lowest values first)")
            st.dataframe(ea["false_negatives"])

    with tab_help:
        st.markdown(
            """
**How it works** – readings are cleaned, aggregated to hourly values and described by how far each
hour is from the typical value for the same weekday/hour and from the previous 24 hours. An
Isolation Forest flags the most isolated hours.

**Limitations**
* The data have no real anomaly labels, so accuracy is measured on *injected* anomalies; real faults may differ.
* "Unusual" is relative to this household's own history, so a new or changing household needs time to build a profile.
* The model flags a fixed share of hours (the slider), so it will flag some hours even in perfectly normal data; it cannot tell *why* an hour is unusual (holiday, fault, guests).
* One household only; results may not transfer to other homes or climates.
"""
        )


main()
