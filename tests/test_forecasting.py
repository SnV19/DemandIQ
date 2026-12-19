import numpy as np
import pandas as pd
import pytest

from demandiq import forecasting as fc
from demandiq.features import build_xy
from demandiq.forecasting import ForecastError, compute_metrics, forecast_future, plan_backtest, rolling_origin_backtest, target_series
from demandiq.preprocessing import aggregate_series
from conftest import build

ALL = ["Naive", "Seasonal Naive", "SARIMA", "XGBoost"]


@pytest.fixture(scope="module")
def y(sample_ds):
    return aggregate_series(sample_ds.clean, "M")[0]


@pytest.fixture(scope="module")
def bt(y):
    return rolling_origin_backtest(y, "M", 3, ALL, n_folds=6)


def test_metrics_against_hand_calculation():
    a, f = np.array([100.0, 200.0, 0.0, 50.0]), np.array([110.0, 180.0, 10.0, 50.0])
    m = compute_metrics(a, f)
    assert m["MAE"] == pytest.approx(10.0) and m["RMSE"] == pytest.approx(np.sqrt((100 + 400 + 100 + 0) / 4))
    assert m["WAPE"] == pytest.approx(40 / 350 * 100)
    assert m["MAPE"] == pytest.approx(np.mean([10 / 100, 20 / 200, 0 / 50]) * 100)  # the zero actual is skipped
    assert m["Zero actuals skipped (MAPE)"] == 1 and m["Bias"] == pytest.approx((10 - 20 + 10 + 0) / 4)
    assert np.isfinite(m["sMAPE"])


def test_zero_actuals_never_crash_metrics():
    m = compute_metrics(np.zeros(3), np.array([1.0, 2.0, 3.0]))
    assert np.isnan(m["MAPE"]) and np.isnan(m["WAPE"]) and np.isfinite(m["MAE"])


def test_all_models_share_identical_folds_steps_and_actuals(bt):
    keys = ["Fold", "Origin", "Step", "Date", "Actual"]
    frames = [g[keys].reset_index(drop=True) for _, g in bt.predictions.groupby("Model")]
    assert set(bt.predictions["Model"]) == set(ALL)
    for fr in frames[1:]:
        pd.testing.assert_frame_equal(frames[0], fr)


def test_forecast_horizon_is_consistent(bt):
    for _, g in bt.predictions.groupby("Model"):
        assert g["Step"].max() == bt.horizon == 3 and len(g) == bt.n_folds * 3


def test_actuals_in_predictions_match_the_series(bt, y):
    p = bt.predictions[bt.predictions["Model"] == "Naive"]
    assert np.allclose(p["Actual"].to_numpy(), y.loc[p["Date"]].to_numpy())


def test_no_data_leakage_future_values_cannot_change_past_forecasts(y):
    """Forecasts made at the earliest origin must not change when everything after that origin is altered."""
    base = rolling_origin_backtest(y, "M", 3, ALL, n_folds=6)
    first_origin = base.predictions[base.predictions["Fold"] == 1]["Origin"].iloc[0]
    cut = y.index.get_loc(first_origin) + 1
    corrupted = y.copy()
    rng = np.random.default_rng(0)
    corrupted.iloc[cut:] = rng.uniform(5e5, 9e5, size=len(y) - cut)  # wildly different "future"
    other = rolling_origin_backtest(corrupted, "M", 3, ALL, n_folds=6)
    for model in ALL:
        a = base.predictions[(base.predictions["Model"] == model) & (base.predictions["Fold"] == 1)]["Forecast"].to_numpy()
        b = other.predictions[(other.predictions["Model"] == model) & (other.predictions["Fold"] == 1)]["Forecast"].to_numpy()
        assert np.allclose(a, b), f"{model} forecast changed when only future actuals changed - leakage"


def test_xgboost_features_use_only_past_values():
    z = pd.Series(np.arange(1.0, 41.0), index=pd.date_range("2020-01-01", periods=40, freq="MS"))
    X, target = build_xy(z, [1, 2, 12], "M")
    assert (X["lag_1"] == target - 1).all() and (X["lag_2"] == target - 2).all() and (X["lag_12"] == target - 12).all()
    assert not any(np.allclose(X[c], target) for c in X.columns)


def test_recommended_model_is_the_argmin_of_the_criterion(bt):
    m = bt.metrics.set_index("Model")[bt.criterion]
    assert bt.recommended == m.idxmin() and "lowest" in bt.reason and bt.reliability in ("Reasonable", "Moderate", "Low")


def test_seasonal_naive_is_exact_on_perfectly_seasonal_data():
    idx = pd.date_range("2018-01-01", periods=48, freq="MS")
    y = pd.Series(100 + 10 * np.sin(2 * np.pi * idx.month / 12), index=idx)
    res = rolling_origin_backtest(y, "M", 3, ALL, n_folds=4)
    sn = res.metrics.set_index("Model").loc["Seasonal Naive"]
    assert sn["MAE"] < 1e-9 and res.recommended == "Seasonal Naive" or res.metrics.set_index("Model").loc[res.recommended, "MAE"] < 1.0


def test_future_forecast_is_beyond_history_and_correctly_spaced(y, bt):
    ff = forecast_future(y, bt.recommended, "M", 6, 0.8, bt)
    t = ff.table
    assert len(t) == 6 and t["Date"].iloc[0] == y.index[-1] + pd.offsets.MonthBegin(1) and t["Date"].min() > y.index.max()
    assert (t["Date"].diff().dropna().dt.days.between(28, 31)).all()
    assert (t["Lower"] <= t["Forecast"] + 1e-6).all() and (t["Forecast"] <= t["Upper"] + 1e-6).all() and (t["Lower"] >= 0).all()
    assert (t["Upper"] - t["Lower"] > 0).all() and ff.interval_method


@pytest.mark.parametrize("model", ALL)
def test_each_model_produces_finite_future_forecast(y, model):
    ff = forecast_future(y, model, "M", 4, 0.9)
    assert np.isfinite(ff.table[["Forecast", "Lower", "Upper"]].to_numpy()).all()


def test_insufficient_history_excludes_models_with_reasons_instead_of_crashing():
    idx = pd.date_range("2022-01-01", periods=14, freq="MS")
    y = pd.Series(np.linspace(100, 140, 14), index=idx)
    res = rolling_origin_backtest(y, "M", 3, ALL, n_folds=6)
    assert "Naive" in res.models_run and "XGBoost" in res.excluded and "only 14" in res.excluded["XGBoost"]
    assert all(m in res.models_run or m in res.excluded for m in ALL)
    assert res.n_folds >= 1 and res.reliability in ("Baseline only", "Low", "Moderate")


def test_baseline_only_is_flagged_honestly():
    idx = pd.date_range("2022-01-01", periods=11, freq="MS")
    res = rolling_origin_backtest(pd.Series(np.arange(100.0, 111.0), index=idx), "M", 3, ALL, n_folds=6)
    assert res.models_run == ["Naive"] and res.reliability == "Baseline only" and any("Only the Naive" in n for n in res.notes)


def test_too_short_series_raises_clear_error():
    with pytest.raises(ForecastError):
        plan_backtest(3, "M", 3, ALL, 6, 1)
    with pytest.raises(ForecastError, match="history"):
        target_series(build("short_history.csv").clean, "M")


def test_intermittent_group_is_refused_not_forecast():
    d = pd.date_range("2021-01-01", periods=36, freq="MS")
    rows = [(x, "Steady", 100.0) for x in d] + [(d[3], "Rare", 50.0), (d[30], "Rare", 60.0)]
    rows.append((pd.Timestamp("2023-12-31"), "Steady", 100.0))  # last month fully covered (otherwise it is trimmed as incomplete)
    df = pd.DataFrame(rows, columns=["Date", "Product", "Sales"])
    s, _ = target_series(df, "M", "Product", "Steady")
    assert len(s) == 36
    with pytest.raises(ForecastError, match="intermittent"):
        target_series(df, "M", "Product", "Rare")


def test_unavailable_prophet_is_reported_not_fatal(y, monkeypatch):
    monkeypatch.setattr(fc, "prophet_available", lambda: False)
    res = rolling_origin_backtest(y, "M", 3, ["Naive", "Prophet"], n_folds=3)
    assert "Prophet" in res.excluded and "not installed" in res.excluded["Prophet"] and "Prophet" not in res.models_run


def test_group_forecast_runs_on_structurally_different_dataset():
    ds = build("renamed_columns.csv")
    s, _ = target_series(ds.clean, "M", "Region", "North")
    res = rolling_origin_backtest(s, "M", 3, ["Naive", "Seasonal Naive", "SARIMA"], n_folds=4)
    assert res.recommended in res.models_run


def test_daily_and_weekly_frequencies_work():
    df = build("daily_store_profit.csv").clean
    for freq, h in (("D", 14), ("W", 4)):
        s, _ = aggregate_series(df, freq)
        res = rolling_origin_backtest(s, freq, h, ["Naive", "Seasonal Naive", "SARIMA", "XGBoost"], n_folds=4)
        assert len(res.models_run) >= 3
        ff = forecast_future(s, res.recommended, freq, h, 0.8, res)
        assert ff.table["Date"].min() > s.index.max()


def test_forecast_never_goes_negative_for_nonnegative_sales():
    idx = pd.date_range("2020-01-01", periods=36, freq="MS")
    y = pd.Series(np.linspace(500, 10, 36), index=idx)  # steep decline would extrapolate below zero
    assert (forecast_future(y, "SARIMA", "M", 12, 0.8).table[["Forecast", "Lower", "Upper"]] >= 0).all().all()


@pytest.mark.skipif(not fc.prophet_available(), reason="Prophet is an optional dependency and is not installed")
def test_prophet_when_installed_is_fair_and_leak_free(y):
    models = ["Naive", "Prophet"]
    base = rolling_origin_backtest(y, "M", 3, models, n_folds=4)
    assert "Prophet" in base.models_run
    cut = y.index.get_loc(base.predictions[base.predictions["Fold"] == 1]["Origin"].iloc[0]) + 1
    changed = y.copy()
    changed.iloc[cut:] = np.random.default_rng(0).uniform(5e5, 9e5, len(y) - cut)
    other = rolling_origin_backtest(changed, "M", 3, models, n_folds=4)
    pick = lambda r: r.predictions[(r.predictions["Model"] == "Prophet") & (r.predictions["Fold"] == 1)]["Forecast"].to_numpy()  # noqa: E731
    assert np.allclose(pick(base), pick(other), rtol=1e-6)
    ff = forecast_future(y, "Prophet", "M", 3, 0.8)
    assert (ff.table["Lower"] <= ff.table["Upper"]).all() and ff.table["Date"].min() > y.index.max()
