# DemandIQ --- Intelligent Sales Forecasting & Analytics

*Turn sales data into smarter decisions.*

DemandIQ is an interactive, upload-driven data science application for
retail analytics and demand forecasting. Upload a CSV or Excel file to
explore sales performance, validate data, compare forecasting models,
detect anomalies, segment customers and products, generate business
insights, and export reports.

**Sample data note:** The included Superstore-style CSV is synthetic,
not real retailer transaction data. It provides a realistic,
reproducible dataset for demonstrating and testing the platform without
exposing confidential customer or business information. Results from
this sample are illustrative, not claims about an actual retailer.


**Live Demo:** [Try DemandIQ](https://demandi-q.streamlit.app/)


## Features

-   **Data upload and validation:** CSV/XLSX support, automatic and
    manual column mapping, data-quality checks, and logged cleaning
    decisions.
-   **Sales analytics:** KPIs, trends, growth, seasonality, category,
    product, region, customer, and profit analysis.
-   **Demand forecasting:** Naive, Seasonal Naive, SARIMA, XGBoost, and
    optional Prophet, evaluated with rolling-origin backtesting.
-   **Model evaluation:** MAE, RMSE, MAPE, sMAPE, WAPE, and Bias, with a
    model recommendation and future forecast intervals.
-   **Anomaly detection:** Residual Z-score, Isolation Forest, and raw
    Z-score comparison with adjustable sensitivity.
-   **Segmentation:** KMeans, PCA visualisation, customer RFM, and
    product ABC/XYZ analysis.
-   **Business insights and exports:** Data-driven findings and CSV,
    Excel, and PDF reports.

## Tech stack

Python · Streamlit · Pandas · NumPy · Plotly · scikit-learn ·
statsmodels · XGBoost · SciPy · openpyxl · XlsxWriter · ReportLab ·
pytest

Prophet is optional. The application runs on CPU and does not require a
GPU.

## Project structure

``` text
DemandIQ/
├── app.py
├── app_legacy.py
├── demandiq/          # Core analytics and application logic
├── pages/             # Streamlit pages
├── sample_data/       # Synthetic retail sample
├── tests/             # Automated tests
├── docs/              # Architecture, methodology, user guide
├── historical/        # Original project files
├── assets/
├── .streamlit/
└── requirements.txt
```

## Installation

**Requirements:** Python 3.11 or later and pip.

### Windows PowerShell

``` powershell
cd path\to\DemandIQ
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### Linux / macOS

``` bash
cd DemandIQ
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed in the terminal, usually
`http://localhost:8501`.

If PowerShell blocks activation, run:

``` powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Alternatively, use `.\.venv\Scripts\python.exe -m streamlit run app.py`
without activating the environment.

## Using DemandIQ

1.  Open the app and choose the sample dataset or upload your own
    CSV/XLSX file.
2.  Review the detected column mappings and data-quality report.
3.  Confirm the dataset and explore the analytics pages.
4.  Run forecasting, anomaly detection, or segmentation.
5.  Review insights and export reports.

A date column and a sales/revenue column are required for time-series
analysis. Quantity, product, category, region, customer, order ID, and
profit columns are optional. Column names can differ and may be mapped
manually.

**Upload limits:** 50 MB and 500,000 rows. CSV and XLSX are supported;
legacy XLS files are not. Cleaned-data Excel export is limited to
100,000 rows.

## Methodology

**Forecasting:** Models are evaluated using rolling-origin backtesting.
Each model trains only on data available before the forecast origin and
predicts the full horizon without seeing future actuals. Models share
the same folds and evaluation points. WAPE is the default selection
metric.

**Anomalies:** The main residual method accounts for trend and
seasonality before identifying unusual deviations. A raw Z-score is
included for comparison because it can flag ordinary seasonal peaks.

**Segmentation:** Features are prepared and standardised before KMeans
clustering. The number of clusters is selected using silhouette scores.
Customer RFM and product ABC/XYZ analyses are also available when the
data supports them.

See `docs/methodology.md` for further details.

## Testing

The project includes **134 automated tests** covering ingestion, schema
detection, preprocessing, forecasting, anomaly detection, segmentation,
exports, application behaviour, and session isolation.

Recorded results: - Development environment: 134 passed. - Clean
installation: 132 passed, 2 optional tests skipped (browser and
Prophet).

Run tests with:

``` bash
pip install -r requirements-dev.txt
python -m pytest
```

## Privacy and limitations

Uploaded data is designed to be processed in memory within the session,
without being sent to external services or intentionally written to
disk. Dataset and result state is isolated to prevent stale results from
appearing after dataset or filter changes.

-   Short histories may limit available forecasting models and backtest
    folds.
-   Some forecast intervals are approximations based on backtest errors.
-   Segment labels are descriptive heuristics, not definitive business
    classifications.
-   Group forecasts may be unavailable for intermittent demand.
-   Currency symbols are for display only; no currency conversion is
    performed.
-   Windows 11 and Streamlit Community Cloud deployment have not yet
    been verified. Development testing was performed on Linux with
    Python 3.12.3.

## Deployment

The app can be prepared for Streamlit Community Cloud by pushing the
project to GitHub and selecting `app.py` as the main file. Deployment
has not yet been verified.

Do not commit private customer data, credentials, or secrets to the
repository.

## Documentation

-   `docs/architecture.md` --- project architecture.
-   `docs/methodology.md` --- analytical and modelling methods.
-   `docs/user_guide.md` --- application usage.

The `historical/` folder preserves the original project material. The
current application computes results from the active dataset rather than
relying on the historical precomputed outputs.

------------------------------------------------------------------------

**DemandIQ** --- retail analytics, forecasting, and demand intelligence.
