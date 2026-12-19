# Architecture

```
app.py                      entry point: page config, theme/CSS, st.navigation, dataset control panel
pages/                      one script per page (thin: layout + calls into the package)
  overview.py   landing page (no data) / overview dashboard
  upload.py     upload -> mapping -> quality report -> confirm
  analytics.py  time, category, product, region, customer, profit, distribution views
  forecasting.py  setup form, run, forecast / model comparison / backtest / method tabs
  anomalies.py  sensitivity + methods, chart, table, downloads
  segmentation.py  KMeans/PCA segments, ABC/XYZ, method notes
  insights.py   fact / interpretation / action cards
  explorer.py   data viewer, profile, removed records, exports, PDF report
demandiq/                   all logic; only state.py, ui.py, cached.py and results.py import Streamlit
  utils.py          constants, formatting, hashing
  ingest.py         safe CSV/XLSX reading (delimiter/encoding sniffing, size/row limits, friendly errors)
  schema.py         column auto-detection + mapping validation
  validation.py     data-quality report (missing, duplicates, invalid dates/values, problem records)
  preprocessing.py  coercion, date parsing, cleaning with removal log, aggregation (partial-period trimming)
  features.py       lag/calendar features for XGBoost
  forecasting.py    models, rolling-origin backtest, metrics, recommendation, future forecast
  anomaly.py        baseline + residual Z-score / Isolation Forest / raw Z-score
  segmentation.py   feature building, KMeans + silhouette, PCA, labels, ABC/XYZ
  analytics.py      KPIs, growth, seasonality, contribution, Pareto, customers, profit
  insights.py       rule-based insights
  reporting.py      CSV / Excel export and the PDF report (reportlab + matplotlib)
  pipeline.py       Dataset object, build_dataset(), run_forecast() and safe_* wrappers
  state.py          session state: sample/upload slots, activation, purging, reset
  cached.py         st.cache_data wrappers (keys are data CONTENTS)
  results.py        returns stored results only if they match the current data selection
  ui.py             CSS/Plotly theme, KPI cards, sticky widgets, global sidebar filters
```

## Data flow
```
upload bytes ──ingest.read_table──► raw DataFrame ──schema.detect_mapping (+ manual edits)──► mapping
raw + mapping ──validation.assess_quality──► QualityReport      raw + mapping ──preprocessing.prepare──► clean + removed + log
                         └────────────── pipeline.build_dataset ──► Dataset(uid) ──► st.session_state["ds_upload"|"ds_sample"]
Dataset.clean ──ui.sidebar_filters──► filtered df ──► analytics / forecasting / anomaly / segmentation / insights / exports
```

## State, isolation and stale results
* Two isolated slots: `ds_sample` and `ds_upload`; `active_source` says which one every page uses. A `Dataset.uid` is a hash of the file content + mapping + options.
* `state.activate()` purges everything derived from the previous dataset (results `res_*`, sticky widget state `s_*`/`w_*`, filters, mapping widgets) whenever the uid changes.
  Re-activating the same dataset keeps its results.
* Analysis results are stored with a **signature** (hash of the filter selection + settings). A page shows a stored result only if its signature matches the current selection, so changing a filter or setting
  never shows an outdated result.
* `st.cache_data` hashes the *contents* of the DataFrames/Series passed in, so a cached result can only be returned for identical data and settings. `cache_data` also gives each session its own copy.
* Uploaded bytes are parsed in memory; nothing is written to disk, logged (only row/column counts are logged) or sent to external services.

## Design decisions
* Logic is separated from Streamlit so it can be unit-tested (`tests/`).
* Pandas offset aliases `MS`, `W-MON`, `D` are used (stable across pandas versions).
* Expensive calls are cached; heavy forecasting runs only when the user presses **Run forecast**.
* Optional features (Prophet) degrade gracefully with an explanatory message.
* `st.navigation` is used instead of the auto-discovered `pages/` mechanism so page order, icons and titles are explicit.
