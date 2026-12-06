# ⚡ Energy Anomaly Detector

**ARTI303 – Programming for Artificial Intelligence · Final Project (Group-2)**
**Use case:** Sustainability – *Detecting unusual energy consumption*

A Python application that loads household electricity-meter data, validates and cleans it, explores it, and uses an **Isolation Forest** (unsupervised machine learning) to flag hours of unusual consumption. Results are shown in an interactive **Streamlit** app and can also be produced from the command line.

> **Team:** Ahmed Mubrak, Badr Baebad, Omar Aboulsamh, Fahad Al-Gosaibi, Faisal Al-Mabrouk, … &nbsp;|&nbsp; **Instructor:** Yazan Al-Omari

---

## 1. Problem definition

| Item | Description |
|---|---|
| **Target user** | Home owners and small building/facility managers who read smart-meter data but cannot inspect it hour by hour |
| **Problem** | Faults, appliances left on, leaks to heaters/AC, or meter failures raise (or collapse) consumption unnoticed until the bill arrives |
| **Objectives** | (1) Load and quality-check meter data, (2) learn what is *normal* for each weekday/hour, (3) flag unusual hours with a plain-language explanation, (4) measure how well detection works |
| **Input** | A `.txt`/`.csv` file of timestamped power readings (minute or hourly) |
| **Output** | Table of flagged hours (value, typical value, ratio, spike/drop, score), charts, downloadable CSV/JSON |
| **Why AI?** | A fixed threshold (e.g. "alert above 3 kW") ignores context: 3 kW is normal at 7 pm and alarming at 3 am. A model that learns the household's own patterns can judge each hour *relative to what is typical*, with no labelled faults required |

**Comparison with existing solutions**

| Solution | Strength | Weakness (addressed here) |
|---|---|---|
| Fixed threshold alerts on utility apps | Simple | No context; many false alarms and missed anomalies |
| Monthly bill comparison | Easy | Far too slow – problems found weeks later |
| Commercial smart-home energy platforms | Polished | Closed, paid, data leaves the home |
| Rolling z-score (our **baseline**) | Transparent | Weak on irregular consumption; evaluated below |
| **This project** | Open source, contextual, explainable, evaluated | Single-household, unsupervised (see §8) |

---

## 2. Dataset and ethics

* **Dataset:** *Individual Household Electric Power Consumption* – one household near Paris, 1-minute readings, **Dec 2006 – Nov 2010** (2,075,259 rows, 9 columns).
* **Source URLs:** UCI Repository – <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption> · Kaggle mirror – <https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set>
* **Citation:** Hebrail, G. & Berard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C58K54>
* **License:** Creative Commons Attribution 4.0 (CC BY 4.0) as stated on the UCI/dataset mirrors – please re-check the dataset page when you submit.
* **Privacy:** public, anonymised data from a single household; no personal or confidential information is uploaded to this repository. Only a 3-week sample (`data/sample/`) is committed.
* **Limitations:** one household; one location/climate; ~1.25 % of readings missing (a few multi-day outages); no ground-truth anomaly labels.

### Getting the data
The full file (~133 MB) is **not** in the repository (GitHub's 100 MB limit). To use it:

1. Download `household_power_consumption.txt` from Kaggle or UCI (links above).
2. Place it in `data/raw/` (git-ignored) or upload it directly in the app.

---

## 3. Project structure

```
energy-anomaly-detector/
├── app.py                    # Streamlit interface (entry point)
├── main.py                   # Command-line entry point
├── config.example.yaml       # Configuration example (copy to config.yaml)
├── requirements.txt
├── src/
│   ├── config.py             # defaults + YAML loading + validation
│   ├── exceptions.py         # project-specific errors
│   ├── logger.py             # console + file logging
│   ├── data_loader.py        # 1 LOAD
│   ├── validation.py         # 2 VALIDATE
│   ├── cleaning.py           # 3 CLEAN  (+ resampling for 6 TRANSFORM)
│   ├── eda.py                # 4 EXPLORE / 5 VISUALIZE
│   ├── features.py           # 6 TRANSFORM (feature engineering)
│   ├── model.py              # AI: Isolation Forest + z-score baseline
│   ├── evaluate.py           # AI evaluation (injected anomalies, error analysis)
│   ├── exporter.py           # 7 EXPORT
│   └── pipeline.py           # glue + 8 SUMMARY
├── tests/                    # pytest suite (36 tests)
├── notebooks/                # Google Colab version of the demo
├── data/sample/              # sample + example inputs (see data/sample/README.md)
└── docs/AI_USAGE_REPORT.md   # AI tool transparency report (template – complete it)
```

---

## 4. Setup and run

Requires **Python 3.10+** (tested on 3.11, 3.12 and 3.13; 3.10 is expected to work but was not tested). Run all commands from the project folder (the app and CLI also find their config, sample data and logs when started from another folder).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) customise settings
cp config.example.yaml config.yaml   # Windows: copy config.example.yaml config.yaml
```

**Run the Streamlit app**
```bash
streamlit run app.py
```
Choose **Use bundled sample** (no download needed) or upload your own file, pick the column to monitor, then press **Run analysis**.

**Run from the command line** (writes CSV/JSON/PNG files to `outputs/`)
```bash
python main.py --input data/sample/sample_household_power.txt --output outputs/sample_run
python main.py --input data/raw/household_power_consumption.txt   # full dataset (~15 s)
python main.py --help
```

**Run the tests**
```bash
pytest -q
```

### Accepted input formats
| Format | Example | Notes |
|---|---|---|
| UCI layout | `Date;Time;Global_active_power;...` with `d/m/yyyy;HH:MM:SS`, `?` = missing | Separator auto-detected |
| Generic CSV | `datetime,Global_active_power` (ISO timestamps) | Any numeric column can be monitored |

Invalid files (empty, no timestamp column, too short, constant, coarser than hourly, mostly missing) are rejected with a clear message – never a stack trace.

---

## 5. Data processing workflow

| # | Step | Where | What happens |
|---|---|---|---|
| 1 | **Load** | `data_loader.py` | Auto-detect separator, parse `Date`+`Time` (or `datetime`), convert `?` to missing, coerce numerics, count bad rows |
| 2 | **Validate** | `validation.py` | Required columns, minimum rows, missing ratio, constant series, duplicates, ordering, negatives, sampling too coarse → report of errors/warnings |
| 3 | **Clean** | `cleaning.py` | Sort, drop duplicate timestamps, negative readings → missing, **interpolate gaps ≤ 3 h only** (long outages stay missing – no invented data), drop rows with no target |
| 4 | **Explore** | `eda.py` | Summary statistics, missing-value profile, correlations |
| 5 | **Visualize** | `eda.py` | Distribution, daily profile (weekday vs weekend), weekday×hour heat-map, correlation matrix, anomalies on timeline, metric comparison |
| 6 | **Transform** | `cleaning.py`, `features.py` | Resample to hourly (power/voltage averaged, sub-meters summed); features: deviation from the typical value for the same weekday-hour, deviation from the previous 24 h, change vs previous hour (absolute and log-ratio), cyclic hour, weekend flag |
| 7 | **Export** | `exporter.py` | `cleaned_hourly.csv`, `anomalies.csv`, `summary.json`, `evaluation_metrics.csv`, PNG figures |
| 8 | **Summary** | `pipeline.py` | Counts, rates, spikes/drops, cleaning statistics, evaluation results |

*Time-series adaptation:* timestamps are the index; gaps are handled by duration (not row count); rolling statistics use time windows and exclude the current point so a spike cannot hide itself.

---

## 6. AI method and evaluation

**Method.** An **Isolation Forest** (scikit-learn) trained – without labels – on contextual features. Points that are easy to isolate with random splits are unusual. The slider *Expected share of unusual hours* sets the `contamination` parameter (default 1 %). A **rolling z-score** detector serves as a transparent baseline. No pretrained model or external API is used.

**Evaluation.** The data contain no real fault labels, so we **inject known anomalies** into the real series and measure recovery (repeated 3× with different seeds; mean ± std):

* **Spikes** – extra load of 1.5–3× the mean hourly consumption (appliance left on / fault)
* **Drops** – reading multiplied by 0.1 on above-median hours (outage / faulty meter)
* 1 % of hours are modified; metrics: precision, recall, F1, ROC-AUC (threshold-free)

**Results on the full dataset** (34,169 hourly points, `seed=123`, default config):

| Detector | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Isolation Forest** | 0.480 ± 0.026 | 0.480 ± 0.026 | **0.480 ± 0.026** | **0.981 ± 0.002** |
| Rolling z-score (baseline) | 0.169 ± 0.010 | 0.365 ± 0.019 | 0.231 ± 0.013 | 0.894 ± 0.011 |

*Harder injection style* (`spike_mode: multiplicative`, spikes = reading × 2.5–4): Isolation Forest F1 **0.303** / ROC-AUC 0.836 vs baseline F1 0.149 / ROC-AUC 0.656. The forest wins under both designs, but absolute numbers depend on how anomalies are simulated.

**Why Isolation Forest's precision, recall and F1 are identical:** the detector is told to flag 1 % of hours and 1 % of hours were injected, so it flags exactly as many hours as there are anomalies (342 of 342). Every miss is then also a false alarm, which forces precision = recall = F1. The baseline has no such fixed budget, so its numbers differ. ROC-AUC is threshold-free and is the fairest single comparison.

**On the real data** the detector flags 342 of 34,169 hours (1.0 %): 326 spikes and 16 drops, e.g. 4.63 kW at 23:00 on a Sunday when ~0.54 kW is typical (8.6×).

**Error analysis** (shown in the app, *AI evaluation* tab): recall is higher for spikes (0.55) than drops (0.33); missed anomalies are mostly injected hours that remain inside normal variation (e.g. a small spike on an already busy evening); the flag budget is **shared** with the real unusual hours already in the data. In our run all 171 "false positives" were hours that the model also flags on the original, un-injected series, so they are probably genuine unusual hours rather than errors, and **precision is a conservative estimate**. Drops are recovered less often (33 %) than spikes (55 %): many missed drops fall on already-low or irregular hours, and missed spikes are smaller (median ≈ 3× typical) than caught ones (≈ 7×).

---

## 7. Testing and reproducibility

* `pytest -q` runs 36 tests covering configuration, loading (UCI + generic, bad timestamps, empty/invalid files), validation, cleaning (gap filling, duplicates, negatives, resampling), features, the detector, anomaly injection reproducibility, evaluation, export, the full pipeline and model save/load, running from a different folder, and headless Streamlit smoke tests.
* All randomness is seeded (`model.random_state`, `evaluation.seed`) – re-running gives identical results.
* **Expected behaviour on example inputs** – see [`data/sample/README.md`](data/sample/README.md).
* Tested with pandas 2.2 – 3.1, scikit-learn 1.9, Streamlit 1.67 on Python 3.11–3.13 (also runs on Google Colab – see `notebooks/`).

---

## 8. Limitations

* Accuracy is measured on **synthetic anomalies**; real faults may look different.
* "Unusual" is relative to the household's own history – a new household needs weeks of data to build a profile.
* The detector always flags a fixed share of hours (the `contamination` setting), so it will flag some hours even on perfectly normal data (about 1 % by default); it cannot say *why* (holiday, guests, fault). Lower the sensitivity slider for stricter alerts.
* One household, one climate; results may not transfer.
* Cleaning does not fill outages longer than 3 h, so those periods are excluded from analysis.

## 9. AI tool transparency
See [`docs/AI_Updated_Usage_Report.md`](docs/AI_Updated_Usage_Report) – lists tools, prompts, suggestions, verification and what the team implemented independently. In case the link does not work, check it in the docs folder.

## 10. Individual contributions

| Member | Contribution |
|---|---|
| Fahad Ghassan Al-Gosaibi | Error analysis and live demonstration of the application
Ahmed Mubarak Alammari | AI method and evaluation results
Badr Abdullah Ba'ebad | Data processing workflow and software engineering practices
Faisal Ahmed Al-Mabrouk | Problem definition and project motivation
Omar Mohammed Aboulsamh | Justification for using AI; dataset selection, source and ethics; limitations and future work |

## 11. Acknowledgements
Dataset: Hebrail & Berard (UCI, CC BY 4.0). Libraries: pandas, NumPy, scikit-learn, matplotlib, seaborn, PyYAML, Streamlit, pytest.
