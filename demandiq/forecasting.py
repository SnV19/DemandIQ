"""Forecasting engine: baselines, SARIMA, XGBoost and (optional) Prophet with fair rolling-origin backtesting.

Fairness guarantees
-------------------
* Every model is trained ONLY on observations before the forecast origin and forecasts the whole
  horizon from that origin ("blind"): no model ever sees actual values inside the test window,
  including the XGBoost model, which forecasts recursively from its own predictions.
* All models are evaluated on exactly the same origins, horizon and actual values.
* No hyper-parameters are tuned on the test windows (model specifications are fixed in advance); the
  backtest is only used to compare models and choose between them.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from .features import build_xy, choose_lags, feature_row
from .preprocessing import SeriesInfo, aggregate_series
from .utils import FREQ_RULE, SEASON_PERIOD, get_logger

log = get_logger("forecasting")

MODELS = ["Naive", "Seasonal Naive", "SARIMA", "XGBoost", "Prophet"]
BASELINES = ("Naive", "Seasonal Naive")
CRITERIA = ["WAPE", "MAE", "RMSE", "sMAPE"]
MIN_FOLDS = 3


class ForecastError(Exception):
    """User-facing forecasting problem (e.g. too little data)."""


# ----------------------------------------------------------------------------- availability
def prophet_available() -> bool:
    try:
        import prophet  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def min_train_obs(model: str, freq: str) -> int:
    m = SEASON_PERIOD[freq]
    table = {
        "Naive": 3,
        "Seasonal Naive": m,
        "SARIMA": {"M": 18, "W": 30, "D": 30}[freq],
        "XGBoost": {"M": 30, "W": 60, "D": 60}[freq],
        "Prophet": {"M": 24, "W": 60, "D": 60}[freq],
    }
    return table[model]


# ----------------------------------------------------------------------------- individual models
def _future_index(last: pd.Timestamp, h: int, freq: str) -> pd.DatetimeIndex:
    rule = FREQ_RULE[freq]
    return pd.date_range(last, periods=h + 1, freq=rule)[1:]


def _naive(train: pd.Series, h: int, freq: str, level: float):
    return np.repeat(train.iloc[-1], h), None, None


def _snaive(train: pd.Series, h: int, freq: str, level: float):
    m = SEASON_PERIOD[freq]
    pattern = train.iloc[-m:].to_numpy()
    return np.tile(pattern, int(np.ceil(h / m)))[:h], None, None


def _sarima(train: pd.Series, h: int, freq: str, level: float):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    m = SEASON_PERIOD[freq]
    seasonal = freq in ("M", "D") and len(train) >= 2 * m + 4  # weekly (m=52) is non-seasonal for speed/stability
    sorder = (0, 1, 1, m) if seasonal else (0, 0, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = SARIMAX(train.to_numpy(), order=(1, 1, 1), seasonal_order=sorder,
                      enforce_stationarity=False, enforce_invertibility=False)
        res = mod.fit(disp=False, maxiter=200)
        fc = res.get_forecast(h)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        ci = np.asarray(fc.conf_int(alpha=1 - level), dtype=float)
    if not np.all(np.isfinite(mean)):
        raise ForecastError("SARIMA did not converge to finite forecasts.")
    return mean, ci[:, 0], ci[:, 1]


def _xgboost(train: pd.Series, h: int, freq: str, level: float):
    from xgboost import XGBRegressor

    y = train.to_numpy(dtype=float)
    n = len(y)
    t = np.arange(n)
    slope, intercept = np.polyfit(t, y, 1)  # linear trend removed because trees cannot extrapolate a trend
    z = pd.Series(y - (intercept + slope * t), index=train.index)
    lags = choose_lags(n, freq)
    X, target = build_xy(z, lags, freq)
    if len(X) < 8:
        raise ForecastError("Not enough rows after creating lag features for XGBoost.")
    model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.9, colsample_bytree=0.9,
                         random_state=42, n_jobs=2, objective="reg:squarederror", verbosity=0)
    model.fit(X, target)
    hist = list(z.to_numpy())
    dates = _future_index(train.index[-1], h, freq)
    out = []
    for i, d in enumerate(dates):
        row = feature_row(hist, d, freq, lags, list(X.columns))
        zhat = float(model.predict(row)[0])
        hist.append(zhat)
        out.append(zhat + intercept + slope * (n + i))
    return np.asarray(out, dtype=float), None, None


def _prophet(train: pd.Series, h: int, freq: str, level: float):
    from prophet import Prophet

    for name in ("cmdstanpy", "prophet"):
        logging.getLogger(name).setLevel(logging.ERROR)
    df = pd.DataFrame({"ds": train.index, "y": train.to_numpy()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Prophet(interval_width=level, yearly_seasonality=len(train) >= (24 if freq == "M" else 120 if freq == "D" else 60),
                    weekly_seasonality=(freq == "D"), daily_seasonality=False)
        m.fit(df)
        future = pd.DataFrame({"ds": _future_index(train.index[-1], h, freq)})
        pred = m.predict(future)
    return pred["yhat"].to_numpy(), pred["yhat_lower"].to_numpy(), pred["yhat_upper"].to_numpy()


_DISPATCH = {"Naive": _naive, "Seasonal Naive": _snaive, "SARIMA": _sarima, "XGBoost": _xgboost, "Prophet": _prophet}


def fit_predict(model: str, train: pd.Series, h: int, freq: str, level: float = 0.8):
    """Fit `model` on `train` only and forecast `h` steps. Returns (mean, lower|None, upper|None)."""
    mean, lo, hi = _DISPATCH[model](train, h, freq, level)
    return np.asarray(mean, dtype=float), lo, hi


# ----------------------------------------------------------------------------- metrics
def compute_metrics(actual: np.ndarray, forecast: np.ndarray) -> dict:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    err = actual - forecast
    nz = actual != 0
    denom = np.abs(actual) + np.abs(forecast)
    ok = denom > 0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err[nz]) / np.abs(actual[nz])) * 100) if nz.any() else np.nan,
        "sMAPE": float(np.mean(2 * np.abs(err[ok]) / denom[ok]) * 100) if ok.any() else np.nan,
        "WAPE": float(np.sum(np.abs(err)) / np.sum(np.abs(actual)) * 100) if np.sum(np.abs(actual)) > 0 else np.nan,
        "Bias": float(np.mean(forecast - actual)),
        "Zero actuals skipped (MAPE)": int((~nz).sum()),
    }


METRIC_NOTES = {
    "MAE": "Average absolute error in the units of sales. Easy to read; depends on the scale of the data.",
    "RMSE": "Like MAE but penalises large misses more heavily.",
    "MAPE": "Average % error. Undefined when actual sales are zero (those points are skipped) and inflated by small actuals.",
    "sMAPE": "Symmetric % error (0-200%). More stable than MAPE near zero but still unreliable for very small values.",
    "WAPE": "Total absolute error divided by total actual sales. Scale-free and safe with zeros - the default selection criterion.",
    "Bias": "Average (forecast - actual). Positive = over-forecasting, negative = under-forecasting.",
}


# ----------------------------------------------------------------------------- backtesting
@dataclass
class BacktestResult:
    freq: str
    horizon: int
    n_folds: int
    step: int
    criterion: str
    predictions: pd.DataFrame            # Model, Fold, Origin, Step, Date, Actual, Forecast
    metrics: pd.DataFrame                # one row per model
    by_step: pd.DataFrame                # MAE per model per step ahead
    by_fold: pd.DataFrame                # criterion per model per fold
    models_run: list[str]
    excluded: dict[str, str] = field(default_factory=dict)
    recommended: str | None = None
    reason: str = ""
    reliability: str = ""
    notes: list[str] = field(default_factory=list)


def plan_backtest(n: int, freq: str, horizon: int, models: list[str], n_folds: int, step: int) -> tuple[list[str], dict[str, str], int, int]:
    """Decide which models can be compared fairly and how many folds are possible.

    Returns (models_to_run, excluded_reasons, folds, min_train_size).
    """
    excluded: dict[str, str] = {}
    candidates = [m for m in MODELS if m in models]
    if "Prophet" in candidates and not prophet_available():
        candidates.remove("Prophet")
        excluded["Prophet"] = "Prophet is not installed (it is an optional dependency)."
    if "Naive" not in candidates:
        candidates.insert(0, "Naive")  # a baseline is always required to judge the other models
    while True:
        min_train = max(min_train_obs(m, freq) for m in candidates)
        folds = min(n_folds, (n - horizon - min_train) // step + 1)
        if folds >= MIN_FOLDS or len(candidates) == 1:
            break
        heaviest = max((m for m in candidates if m != "Naive"), key=lambda m: min_train_obs(m, freq))
        candidates.remove(heaviest)
        excluded[heaviest] = (f"Needs at least {min_train_obs(heaviest, freq)} {_unit(freq)}s of training data plus the forecast horizon "
                              f"to be evaluated on {MIN_FOLDS}+ folds; only {n} are available.")
    if folds < 1:
        raise ForecastError(f"Only {n} {_unit(freq)}s of history are available - too few to backtest even the simplest model with a {horizon}-step horizon. "
                            f"Use a shorter horizon or a finer frequency.")
    return candidates, excluded, folds, min_train


def _unit(freq: str) -> str:
    return {"M": "month", "W": "week", "D": "day"}[freq]


def rolling_origin_backtest(
    y: pd.Series, freq: str, horizon: int, models: list[str], n_folds: int = 6, step: int = 1,
    criterion: str = "WAPE", level: float = 0.8,
) -> BacktestResult:
    n = len(y)
    run, excluded, folds, min_train = plan_backtest(n, freq, horizon, models, n_folds, step)
    last_origin = n - horizon
    origins = [last_origin - step * k for k in range(folds)][::-1]
    rows, failed = [], {}
    for model in run:
        try:
            part = []
            for f, o in enumerate(origins):
                train = y.iloc[:o]
                test = y.iloc[o:o + horizon]
                mean, _, _ = fit_predict(model, train, horizon, freq, level)
                for k in range(horizon):
                    part.append((model, f + 1, y.index[o - 1], k + 1, test.index[k], float(test.iloc[k]), float(mean[k])))
            rows.extend(part)
        except Exception as exc:  # noqa: BLE001 - a failing model is reported, not fatal
            failed[model] = f"Failed during backtesting: {exc}"
            log.warning("Model %s failed in backtest: %s", model, exc)
    excluded.update(failed)
    run = [m for m in run if m not in failed]
    pred = pd.DataFrame(rows, columns=["Model", "Fold", "Origin", "Step", "Date", "Actual", "Forecast"])
    if pred.empty:
        raise ForecastError("No model could be evaluated on this series.")
    pred["Error"] = pred["Actual"] - pred["Forecast"]

    metric_rows = []
    for model, g in pred.groupby("Model", sort=False):
        met = compute_metrics(g["Actual"], g["Forecast"])
        metric_rows.append({"Model": model, **met})
    metrics = pd.DataFrame(metric_rows)
    by_step = pred.groupby(["Model", "Step"]).apply(lambda g: np.mean(np.abs(g["Error"])), include_groups=False).rename("MAE").reset_index()
    by_fold = pred.groupby(["Model", "Fold"]).apply(lambda g: compute_metrics(g["Actual"], g["Forecast"])[criterion], include_groups=False).rename(criterion).reset_index()

    res = BacktestResult(freq, horizon, folds, step, criterion, pred, metrics, by_step, by_fold, run, excluded)
    _recommend(res)
    n_points = folds * horizon
    if len(run) == 1:
        res.reliability = "Baseline only"
        res.notes.append("Only the Naive baseline could be evaluated: there is not enough history at this frequency for the other models, so no model comparison is possible. "
                         "Try a finer frequency (weekly or daily) or add more history.")
    elif folds < 3 or n_points < 12:
        res.reliability = "Low"
    elif folds < 6:
        res.reliability = "Moderate"
    else:
        res.reliability = "Reasonable"
    res.notes.append(
        f"Each model was refit at {folds} different forecast origins (step {step}) and asked to forecast {horizon} {_unit(freq)}(s) ahead "
        f"without seeing the actual values - {n_points} out-of-sample points per model."
    )
    if res.reliability != "Reasonable":
        res.notes.append("The number of backtest folds is limited, so differences between models may be due to chance. Treat the ranking as indicative, not conclusive.")
    return res


def _recommend(res: BacktestResult) -> None:
    m = res.metrics.set_index("Model")
    crit = res.criterion
    valid = m[crit].dropna()
    if valid.empty:
        res.recommended, res.reason = None, f"{crit} could not be computed (all actual values are zero)."
        return
    best = valid.idxmin()
    res.metrics["Rank"] = res.metrics[crit].rank(method="min").astype("Int64")
    res.recommended = best
    base_names = [b for b in BASELINES if b in valid.index]
    base_best = valid[base_names].min() if base_names else np.nan
    txt = f"{best} had the lowest {crit} ({valid[best]:.1f}{'%' if crit != 'MAE' and crit != 'RMSE' else ''}) across {res.n_folds} backtest folds x {res.horizon} steps."
    if best in BASELINES:
        txt += " No statistical or machine-learning model beat the simple baselines on this data, so the simple baseline is recommended."
    elif base_names and np.isfinite(base_best) and base_best > 0:
        gain = (base_best - valid[best]) / base_best * 100
        txt += f" That is {gain:.0f}% lower {crit} than the best naive baseline."
        if gain < 5:
            txt += " The improvement is small, so a simple baseline may be just as reliable."
    res.reason = txt


# ----------------------------------------------------------------------------- future forecast
@dataclass
class FutureForecast:
    model: str
    freq: str
    horizon: int
    table: pd.DataFrame      # Date, Forecast, Lower, Upper
    interval_method: str
    level: float


def _empirical_sigma(bt: BacktestResult | None, model: str, h: int, y: pd.Series) -> np.ndarray:
    if bt is not None and model in bt.metrics["Model"].values:
        g = bt.predictions[bt.predictions["Model"] == model]
        sig = g.groupby("Step")["Error"].apply(lambda e: float(np.sqrt(np.mean(e ** 2)))).reindex(range(1, h + 1))
        sig = sig.ffill().bfill()
        if sig.notna().all():
            return sig.to_numpy()
    d = y.diff().dropna()
    base = float(d.std()) if len(d) > 2 else float(y.std() or 1.0)
    return base * np.sqrt(np.arange(1, h + 1))


def forecast_future(y: pd.Series, model: str, freq: str, horizon: int, level: float = 0.8, bt: BacktestResult | None = None) -> FutureForecast:
    """Refit `model` on ALL history and forecast beyond the last observed period."""
    if len(y) < min_train_obs(model, freq):
        raise ForecastError(f"{model} needs at least {min_train_obs(model, freq)} {_unit(freq)}s of history; {len(y)} available.")
    mean, lo, hi = fit_predict(model, y, horizon, freq, level)
    dates = _future_index(y.index[-1], horizon, freq)
    if lo is None or hi is None:
        sigma = _empirical_sigma(bt, model, horizon, y)
        z = norm.ppf((1 + level) / 2)
        lo, hi = mean - z * sigma, mean + z * sigma
        method = ("Approximate interval from the model's own out-of-sample backtest errors (normal assumption)."
                  if bt is not None else "Rough interval from historical period-to-period variability (no backtest available).")
    else:
        method = f"Model-based {int(level * 100)}% prediction interval."
    nonneg = bool((y >= 0).all())
    if nonneg:
        mean, lo, hi = np.maximum(mean, 0), np.maximum(lo, 0), np.maximum(hi, 0)
    table = pd.DataFrame({"Date": dates, "Forecast": mean, "Lower": lo, "Upper": hi})
    return FutureForecast(model, freq, horizon, table, method + (" Values below zero were set to zero." if nonneg else ""), level)


# ----------------------------------------------------------------------------- series selection
def target_series(
    df: pd.DataFrame, freq: str, group_col: str | None = None, group_value: str | None = None,
    fill: str = "zero", min_periods: int = 8,
) -> tuple[pd.Series, SeriesInfo]:
    """Total sales, or the series of one category/region/product, with checks against misleading forecasts."""
    s, info = aggregate_series(df, freq, "Sales", fill=fill, trim_partial=True)  # the common time grid of ALL data
    if group_col and group_value is not None:
        sub = df[df[group_col] == group_value]
        own, _ = aggregate_series(sub, freq, "Sales", fill="zero", trim_partial=False)
        # Place the group on the full grid: periods before/after its own first/last sale (and gaps) are zero sales,
        # so a product that stopped selling or sells rarely is not mistaken for a steady series.
        s = own.reindex(s.index, fill_value=0.0)
        s.name = "Sales"
        info.notes.append(f"Periods in which '{group_value}' had no sales were treated as zero.")
    if len(s) < min_periods:
        raise ForecastError(f"Only {len(s)} {_unit(freq)}(s) of history are available for this selection; at least {min_periods} are needed to forecast.")
    if group_col and group_value is not None:
        nonzero = float((s != 0).mean())
        if nonzero < 0.6:
            raise ForecastError(
                f"'{group_value}' has sales in only {nonzero * 100:.0f}% of the {_unit(freq)}s (intermittent demand). "
                "Forecasting it would be misleading with these methods - try a coarser frequency or a broader group."
            )
    if (s == 0).all():
        raise ForecastError("The selected series contains only zero sales.")
    return s, info
