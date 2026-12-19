# User guide

## Getting started
1. Open DemandIQ. Choose **Explore sample data** (Superstore) or **Upload a file** (CSV or Excel `.xlsx`).
2. After an upload: check the detected columns, correct any wrong ones, review the data-quality report and press **Confirm and analyse**.
3. Use the sidebar to move between pages. The **filters** (date range, category, region, product, customer) apply to every page. **Time granularity** controls trend charts.

## What your file needs
* One row per transaction / order line.
* **Required:** a date column and a sales (revenue) column.
* **Optional:** quantity, product, category, region/location, customer, order ID, profit. Missing optional columns simply switch off the analyses that need them.
* Column names can differ (`Revenue`, `Units Sold`, `Territory`, `Transaction Date`...). If DemandIQ guesses wrong, choose the right column in the dropdown.
* If your dates look like `03/04/2020` and the order is ambiguous, set the date format under *Cleaning and display settings*.

## Pages
* **Overview** - KPIs, trend, category / region / product charts, distribution, profit or quantity view.
* **Data Upload & Configuration** - upload, mapping, quality report, problematic rows.
* **Sales Analytics** - time (growth, year-over-year, seasonality), categories, products (Pareto), regions, customers, profitability, distributions and correlation.
* **Sales Forecasting** - choose target (total, or one category/region/product), frequency, horizon, models and backtest folds, then **Run forecast**. The page shows the recommended model and why,
  the forecast with prediction interval, a model comparison, backtest details and the methodology. A "Baseline only" or "Low" reliability warning means the history is too short for a trustworthy comparison.
* **Anomaly Detection** - pick frequency, sensitivity and methods; flagged periods appear on the chart and in a table with expected value, deviation and reason.
* **Demand Segmentation** - segment products or customers; see segment map, sizes, profiles; ABC/XYZ tab for inventory-style classes.
* **Business Insights** - fact / interpretation / action cards. Press *Run default analyses* to add forecast and anomaly insights.
* **Data Explorer** - search/sort the original or processed data, column profile, removed records, and **Exports & report** (CSV, Excel and a PDF report).

## Switching and resetting
* **Upload new** replaces the uploaded dataset; **Use sample** switches to the sample; **Back to my upload** returns. Results from the previous dataset are cleared on every switch.
* **Reset** forgets all datasets, settings and results of the session.

## Tips
* Monthly frequency needs ~2+ years of history for the full model comparison. With less, try weekly or daily frequency.
* A product/region forecast is refused if it sold in fewer than 60% of the periods (intermittent demand).
* Treat insights' "possible interpretation" as hypotheses to check, not conclusions.
