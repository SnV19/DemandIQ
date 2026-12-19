# Methodology

This document explains exactly how DemandIQ analyses data, why those choices were made, and where the methods are limited.

## 1. Why the original evaluation was replaced

The v1 project compared three models on **one 3-month holdout** (Oct-Dec 2018) and reported SARIMA as "best". Re-running the
comparison shows how fragile that is (monthly total sales, Superstore sample):

| Evaluation | Naive | Seasonal Naive | SARIMA | XGBoost | Winner |
|---|---|---|---|---|---|
| Single 3-month holdout (MAE) | **14,538** | 23,148 | 18,904 | 19,422 | **Naive** |
| Rolling backtest, 6 folds x 3 steps (WAPE %) | 26.6 | 26.8 | **18.1** | 21.7 | SARIMA |
| Rolling backtest, 6 folds x 6 steps (WAPE %) | 39.1 | 25.0 | **21.2** | 22.1 | SARIMA |

On three test points a trivial "repeat last month" forecast looked best; with many origins SARIMA wins consistently. In addition the
v1 XGBoost model was fed the *actual* previous months while forecasting the test months, so it was not forecasting "blind" like the other
models. DemandIQ fixes both problems.

## 2. Data preparation

* **Column mapping** (`schema.py`): names are normalised and matched against synonym lists in priority order, then confirmed by looking at
  the *contents* (a date column must parse as dates, a sales column must be numeric). Decoys such as `Ship Date`, `Sales Rep`, `Row ID` or
  `Unit Price` are rejected. A column is never mapped twice. Everything can be corrected manually.
* **Cleaning** (`preprocessing.py`): rows with an unreadable date or sales value cannot be analysed and are removed; exact duplicate rows are
  removed by default (switchable); negative sales are kept by default (returns); missing text fields become `Unknown`; missing quantity/profit stay missing.
  Every removed row is kept in a table with its reason and original row number. The original upload is never modified.
* **Dates**: DD/MM vs MM/DD is detected from the values (any day > 12 settles it); if it cannot be determined, month-first is assumed and the
  user is told. It can be set explicitly.
* **Aggregation**: sales are summed per day, week (Monday start) or month. **Incomplete first/last periods are dropped** for time-series models (a month that
  ends mid-way would look like a sales collapse). Periods with no transactions are counted as zero sales *by default and the assumption is shown*; interpolation is an option.
  Group series (a category, region or product) are placed on the full date grid so that a product that stopped selling is not mistaken for a steady series.

## 3. Forecasting (`forecasting.py`)

| Model | Specification (fixed in advance, nothing is tuned on test data) |
|---|---|
| Naive | Last observed value repeated |
| Seasonal Naive | The last full season repeated (12 months / 7 days / 52 weeks) |
| SARIMA | ARIMA(1,1,1) plus seasonal (0,1,1,m) when there are at least 2m+4 observations (monthly and daily); weekly data uses the non-seasonal part only (m=52 is too heavy and unstable) |
| XGBoost | 200 depth-3 trees on lagged values (1,2,3,6,12 monthly), a rolling mean and calendar features, after removing a linear trend (trees cannot extrapolate trends); forecasts **recursively** from its own predictions |
| Prophet *(optional)* | Default trend + seasonality, interval width = chosen level |

### Rolling-origin backtesting
For `F` origins (default 6, step 1) and horizon `h`: train every model **only on data before the origin**, forecast `h` periods without seeing any actual
value, compare with the actuals. All models use identical origins, steps and actual values (checked by tests).
Leakage is tested directly: changing every value after the first origin leaves that fold's forecasts of every model unchanged.
Models whose minimum history requirement cannot be met with at least 3 folds are **excluded with a stated reason** instead of being evaluated on fewer points.
If only the Naive baseline can be evaluated the result is labelled "Baseline only".

### Metrics
MAE, RMSE, MAPE (zero actuals are skipped and counted), sMAPE, WAPE (= sum|error| / sum|actual|, safe with zeros), Bias.
The default selection metric is WAPE. The recommended model is the argmin of the chosen metric, and the reason text states how much better it is than the best naive baseline
(and warns when the gain is under 5%). Reliability is "Low" with fewer than 3 folds or 12 test points, "Moderate" below 6 folds, otherwise "Reasonable".
**Caveat:** the same backtest both compares and selects models, so the winner's score is mildly optimistic; no hyper-parameters are tuned on it.

### Final forecast and intervals
The chosen model is refit on **all** history and forecasts beyond the last observation. SARIMA and Prophet use their own prediction intervals; for the other models the interval is
`forecast +/- z * RMSE_k` where `RMSE_k` is that model's backtest RMSE at step `k` (a normal approximation, labelled as approximate). Forecasts below zero are set to zero.

## 4. Anomaly detection (`anomaly.py`)

1. **Expected level** - a robust (Huber) regression with a linear trend (quadratic with >= 5 cycles) and seasonal effects (month-of-year for monthly, day-of-week for daily,
   month-of-year for long weekly/daily series). Skewed non-negative series (typically daily sales) are fitted on a log scale. Chosen after comparing against STL, which
   over-fitted short series (7-18 false alarms per clean 48-month series in simulation).
2. **Residual z-score** - residual / scale, where the scale is the standard deviation of residuals after trimming provisional outliers, corrected for the degrees of freedom used by the
   baseline. In 300 simulated clean series this gives 0.35 false alarms per series at |z| > 3.0 and 0.13 at 3.5, versus 1.2 for a plain MAD scale, and still detects 8-sigma anomalies every time.
3. **Isolation Forest** on (residual, % deviation). Because it flags a fixed share by construction, a flag is only reported if |z| >= 2 as well.
4. **Raw Z-score** is offered only as a baseline to demonstrate why seasonality adjustment matters.

Sensitivity maps to transparent parameters: Low |z| > 3.5 / contamination 2%; Medium 3.0 / 5%; High 2.5 / 10%. Each anomaly shows date, actual, expected, deviation, methods, severity and a
plain-language reason. An anomaly is an unusual observation - not automatically an error or a problem.

## 5. Segmentation (`segmentation.py`)

* **Entities**: customers (RFM-style: monetary, frequency, average order value, recency, quantity) or products (sales, quantity, orders, order value, recency, demand variability (CV of monthly sales),
  growth (last third vs first third of the period)). Only features the dataset supports are built. Shipping time is *not* used.
* **Preparation**: features that are >30% missing, constant, or almost identical to another (|r| > 0.95) are dropped; missing values are median-filled; heavily skewed features
  (|skew| > 1) get a signed log transform; everything is standardised.
* **Choosing k**: KMeans (10 restarts, fixed seed) for k = 2..8; highest silhouette wins, except that k = 3 is preferred over k = 2 when within 0.02 (k = 2 rarely helps a business). The user can override k.
  Low silhouette (< 0.25) is reported openly.
* **PCA** is used only to draw the clusters in 2D; the clustering uses all features.
* **Labels** come from each cluster's profile (z-scores of its features) - e.g. the highest value cluster becomes "High-Value Customers", the least recent becomes "Lapsed / At-Risk",
  high volume products "High-Demand", high CV "Volatile-Demand", strong positive/negative growth "Growing/Declining". Names are made unique and every segment has a statistics-based description.
  Tests verify that labels match the actual cluster statistics.
* **ABC/XYZ** (>= 12 months): ABC by cumulative sales share (80/15/5), XYZ by CV of monthly sales (< 0.5 / < 1.0 / >= 1.0); items sold in fewer than 3 months are not classified.

## 6. Business insights (`insights.py`)
Rule-based, computed from the filtered data, and only emitted when the dataset supports them and the finding is non-trivial (e.g. a category share, growth over the last 12 vs previous 12 months,
Pareto concentration, declining products that were previously steady sellers, erratic demand, seasonality peaks, customer concentration/repeat rate, profit and loss-makers; plus forecast and anomaly insights
when those analyses were run for the current selection). Each insight has three separate parts: **observed fact**, **possible interpretation** (hypothesis) and **suggested action**.

## 7. Known limitations
* Forecasts extrapolate history; promotions, price changes, stock-outs and shocks are invisible to them.
* With short histories (< ~30 months monthly) fewer models can be evaluated, and rankings can change when new data arrives.
* Prediction intervals for Naive / Seasonal Naive / XGBoost are approximations.
* Weekly SARIMA has no seasonal component; weekly seasonality is captured only by Seasonal Naive, XGBoost and Prophet.
* Segment labels are heuristics derived from cluster statistics; silhouette scores on retail data are often low, so segments overlap.
* Currency is not converted or detected; the symbol is a display setting.
