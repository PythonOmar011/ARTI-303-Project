# Sample and example inputs

| File | What it is | Expected behaviour |
|---|---|---|
| `sample_household_power.txt` | 21 days (2–22 June 2007, 30,240 minute readings) cut from the real UCI dataset, original format | Loads; 41 missing readings are interpolated (287 values incl. other columns); 504 hours analysed; ~6 hours flagged (≈1 %); app shows all tabs |
| `generic_hourly_example.csv` | 10 days of hourly `datetime,Global_active_power` derived from the same data | Loads with auto-detected `,` separator and ISO dates (2 June 2007 – 11 June 2007); 240 hours analysed; ~3 hours flagged |
| `invalid_missing_columns.csv` | Columns `foo,bar` only | Rejected: "No timestamp column found…" |
| `invalid_too_short.txt` | Valid layout but only 2 rows | Rejected: "Only 2 rows; at least 200 are required." |

Try them:
```bash
python main.py --input data/sample/sample_household_power.txt --output outputs/sample_run
python main.py --input data/sample/invalid_too_short.txt      # prints ERROR, exit code 1
```
In the app, upload any of these files to see the same behaviour (errors appear as red messages).
