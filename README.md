# DemandIQ - Intelligent Sales Forecasting, Analytics & Demand Intelligence Platform

*Turn Sales Data Into Smarter Decisions.*

DemandIQ is an interactive, upload-driven data-science application. Upload a CSV or Excel sales file (or explore the built-in Superstore sample) and it
checks the data, finds the right columns, and builds analytics, **fairly validated forecasts**, anomaly detection, demand segmentation, business insights and downloadable reports -
all computed from the active dataset, nothing hardcoded or precomputed.

> This is version 2. The original internship dashboard is preserved as `app_legacy.py`, and all original files are in `historical/`.

## Features
* **Upload & schema detection** - CSV/XLSX, automatic column mapping (`Revenue`, `Units Sold`, `Territory`, `Transaction Date`...), manual correction, data-quality report, every removed row logged with its reason.
* **Sales analytics** - KPIs, trends, growth, year-over-year, seasonality, category / product (Pareto) / region / customer / profit analysis, distributions, correlation. Global filters apply everywhere.
* **Forecasting** - Naive, Seasonal Naive, SARIMA, XGBoost and optional Prophet; **rolling-origin backtesting** with identical folds for every model (no leakage), MAE / RMSE / MAPE / sMAPE / WAPE, a recommended model with the reason,
  a true future forecast with prediction intervals, total or per category / region / product.
* **Anomaly detection** - seasonality-adjusted Residual Z-score and Isolation Forest (plus a raw Z-score baseline), Low/Medium/High sensitivity, an explanation for every flagged period.
* **Demand segmentation** - KMeans with silhouette-chosen k, PCA map, data-driven segment labels, RFM for customers, ABC/XYZ for products.
* **Business insights** - fact / interpretation / suggested action, generated from the data.
* **Exports** - CSV, Excel and a PDF analysis report.
* **Privacy** - data is processed in memory in your session only; nothing is sent to external services or written to disk.

## Technology
Python 3.11+, Streamlit, Pandas, NumPy, Plotly, scikit-learn, statsmodels, XGBoost, SciPy, openpyxl/xlsxwriter, reportlab + matplotlib (PDF), pytest. Prophet is optional. CPU only - no deep learning or GPU.

## Folder structure
```
DemandIQ/
├── app.py                 entry point (navigation, theme, dataset controls)
├── app_legacy.py          original v1 dashboard (backup)
├── requirements.txt       runtime dependencies (pinned)
├── requirements-optional.txt   Prophet (optional)
├── requirements-dev.txt   test tools
├── demandiq/              application logic (ingest, schema, validation, preprocessing, forecasting, anomaly, segmentation, ...)
├── pages/                 Streamlit pages
├── assets/                logo and CSS
├── .streamlit/config.toml theme and upload limit
├── sample_data/           Superstore sample
├── historical/            ORIGINAL project: notebook, summary.pdf, data, charts, models, outputs
├── tests/                 134 tests + synthetic test datasets
└── docs/                  architecture.md, methodology.md, user_guide.md
```

## Install and run on Windows 11 (PowerShell) - step by step

**0. One-time: install Python.** Download Python 3.12 from <https://www.python.org/downloads/>. In the installer tick **"Add python.exe to PATH"**. Then open a new PowerShell window and check:
```powershell
python --version        # should print Python 3.11.x, 3.12.x or newer
```

**1. Extract the ZIP** (right-click -> *Extract All...*), e.g. to `C:\Users\<you>\DemandIQ`.

**2. Open the folder in VS Code** (*File -> Open Folder...*), then open a terminal (*Terminal -> New Terminal*; make sure it is **PowerShell**). Or in PowerShell:
```powershell
cd C:\Users\<you>\DemandIQ
```

**3. Create a virtual environment** (an isolated Python for this project):
```powershell
python -m venv .venv
```

**4. Activate it:**
```powershell
.\.venv\Scripts\Activate.ps1
```
You should now see `(.venv)` at the start of the prompt.

**5. Install the requirements:**
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**6. Start the app:**
```powershell
streamlit run app.py
```
Your browser opens at <http://localhost:8501>. Press `Ctrl+C` in the terminal to stop it. Next time you only need steps 2 (open folder), 4 and 6.

### Common PowerShell problems
| Problem | Fix |
|---|---|
| `...Activate.ps1 cannot be loaded because running scripts is disabled on this system` | Run once: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` (answer `Y`), then activate again. |
| Still blocked | Skip activation and call the environment's Python directly: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run app.py`. Or use Command Prompt (`cmd`) and `.venv\Scripts\activate.bat`. |
| `'python' is not recognized` | Python was installed without PATH. Re-run the installer and tick *Add python.exe to PATH*, or use `py -3.12 -m venv .venv`. |
| `streamlit : The term 'streamlit' is not recognized` | The environment is not active - repeat step 4 (or use `python -m streamlit run app.py`). |
| `pip install` fails with a version error | Your Python is too old. Install Python 3.11 or 3.12 and recreate `.venv` (delete the folder first). |
| Port already in use | `streamlit run app.py --server.port 8502` |

### Optional: enable the Prophet model
```powershell
pip install -r requirements-optional.txt
```
DemandIQ works without it; if Prophet is missing the Forecasting page says so and skips it.

## Using the app
* **Sample dataset:** on the start page press **Explore sample data**. It goes through the same pipeline as an upload.
* **Your own dataset:** press **Upload a file** (or *Data Upload & Configuration* in the sidebar), choose a `.csv` or `.xlsx`, check the detected columns, review the quality report and press **Confirm and analyse**.
* **Supported columns:** *required* - a date and a sales/revenue column. *Optional* - quantity, product, category, region/location, customer, order/transaction ID, profit. Column names may differ; you can remap manually.
  Limits: 50 MB and 500,000 rows; `.xls` is not supported (save as `.xlsx`).
* Switch datasets any time with **Upload new / Use sample / Back to my upload**; **Reset** clears the session. Results of the previous dataset are always discarded.
See `docs/user_guide.md` for a page-by-page guide.

## Methodology in brief
Full details and limitations are in `docs/methodology.md`.
* **Forecast evaluation:** each model is refit at several historical origins and forecasts the horizon *without seeing the actuals*; all models share the same origins and test points; no tuning on the test windows.
  (The v1 evaluation used one 3-point holdout, on which a naive forecast actually beat SARIMA - see the table in the methodology.)
* **Model choice:** lowest WAPE (selectable metric) over the backtest; reasons, reliability and excluded models are shown. Short histories use fewer models and are labelled honestly.
* **Anomalies:** expected level = robust trend + seasonal regression; flags are z-scores of the residual, so normal seasonal peaks are not reported.
* **Segmentation:** business features (RFM / demand volume, variability, growth), log scaling, KMeans, silhouette-based k, PCA only for plotting, labels derived from cluster statistics.

## Testing
```powershell
pip install -r requirements-dev.txt
python -m pytest
```
The suite has 134 tests: ingestion, schema detection, preprocessing, forecasting fairness and leakage, anomaly detection, segmentation, exports, session-state isolation and end-to-end app flows (Streamlit `AppTest`). The Prophet test runs only if Prophet is installed.
An optional real-browser test (`tests/test_browser_e2e.py`) needs `pip install playwright` and `python -m playwright install chromium`; it is skipped otherwise. Regenerate the synthetic test files with `python tests/make_datasets.py`.

## Deploy on Streamlit Community Cloud
1. **Put the project on GitHub.** Create a new (public or private) repository, then from the project folder in PowerShell:
   ```powershell
   git init
   git add .
   git commit -m "DemandIQ v2"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<your-repo>.git
   git push -u origin main
   ```
   Files to include: everything in this folder. `.gitignore` already excludes `.venv`, caches and logs. Do not commit real customer data.
2. Go to <https://share.streamlit.io>, sign in with GitHub and press **Create app** -> *Deploy a public app from GitHub*.
3. Choose your repository and branch `main`, and set **Main file path** to `app.py`.
4. Open **Advanced settings** and choose **Python 3.12** (3.11 or newer is required).
5. Press **Deploy**. Streamlit installs `requirements.txt` automatically (`.streamlit/config.toml` supplies the theme and the 50 MB upload limit).
6. **Prophet on the cloud (optional):** add the line `prophet==1.6.0` to `requirements.txt` and redeploy. It makes the build slower and uses more memory; without it the app works and skips Prophet.
7. **Troubleshooting:** open *Manage app -> logs*. *ModuleNotFoundError* = a package is missing from `requirements.txt`; *version errors* = Python version too old (step 4); *app restarts / out of memory* = use a smaller upload or remove Prophet.
   The app uses only relative paths, so no Windows paths need changing. Free-tier resources are limited, so very large uploads may fail.

## Known limitations
* **Not verified on Windows 11 or on Streamlit Cloud.** It was developed and tested on Linux with Python 3.12; the instructions above follow standard Windows practice, and all dependencies publish Windows wheels, but they were not executed on Windows. The app has not been deployed.
* Forecast quality is bounded by the data: with fewer than ~30 monthly observations only some models can be evaluated, and with very few the app labels the result "Baseline only" or "Low reliability".
* Prediction intervals for Naive, Seasonal Naive and XGBoost are approximations based on backtest errors.
* Weekly SARIMA is non-seasonal; Prophet is optional and was tested only through the backtest on the sample data.
* Segment names are heuristics derived from cluster statistics; silhouette scores on retail data are often low, so segments overlap.
* Product/category/region forecasts are refused for intermittent demand (sales in < 60% of periods).
* Limits: 50 MB / 500,000 rows, `.csv` and `.xlsx` only; Excel export of the cleaned data is offered up to 100,000 rows; currency is a display symbol only (no conversion).
* Insights are rule-based observations; their interpretations are hypotheses, not proven causes.
* AppTest cannot see the entry script's sidebar buttons after navigation, so those buttons are covered by the optional real-browser test and by session-state tests instead.

## Original project
`historical/` holds the original notebook, summary, data, charts, models and outputs unchanged; `app_legacy.py` runs the original dashboard (`streamlit run app_legacy.py`). The new application does not use any of those files.
No licence file is included - add one if you plan to publish the repository.
