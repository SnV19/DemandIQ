import numpy as np
import pandas as pd
import pytest

from demandiq.anomaly import AnomalyError, detect_anomalies
from demandiq.preprocessing import aggregate_series
from conftest import build

INJECTED = ["2019-11-01", "2021-02-01", "2022-05-01"]


@pytest.fixture(scope="module")
def injected():
    return aggregate_series(build("injected_anomalies.csv").clean, "M")[0]


def test_injected_anomalies_are_found_with_few_false_alarms(injected):
    res = detect_anomalies(injected, "M", "Medium")
    found = {str(d.date()) for d in res.anomalies["Date"]}
    assert set(INJECTED) <= found and len(found) <= 5
    row = res.anomalies[res.anomalies["Date"] == "2021-02-01"].iloc[0]
    assert row["Direction"] == "Drop" and row["Deviation %"] < -30 and row["Reason"] and "below" in row["Reason"]


def test_results_have_explanations(injected):
    a = detect_anomalies(injected, "M").anomalies
    for col in ("Date", "Actual", "Expected", "Residual", "Deviation %", "Methods", "Reason", "Severity", "Direction"):
        assert col in a.columns
    assert (a["Reason"].str.len() > 20).all() and (a["Methods"].str.len() > 0).all()


def test_sensitivity_is_monotonic(injected):
    n = [detect_anomalies(injected, "M", s).n_anomalies for s in ("Low", "Medium", "High")]
    assert n[0] <= n[1] <= n[2]
    noisy = aggregate_series(build("minimal_date_amount.csv").clean, "D")[0]  # a noisier series where the settings must differ
    m = [detect_anomalies(noisy, "D", s).n_anomalies for s in ("Low", "Medium", "High")]
    assert m[0] < m[1] < m[2]


def test_seasonal_peaks_are_not_flagged_by_residual_methods_but_are_by_raw_zscore():
    """Nov/Dec are 6x higher every year. Seasonality-adjusted detection must not call them anomalies (checked over 20 random series)."""
    idx = pd.date_range("2018-01-01", periods=48, freq="MS")
    adj_flags, peak_flags, raw_peak_hits = [], 0, []
    for seed in range(20):
        y = pd.Series(np.where(idx.month.isin([11, 12]), 600.0, 100.0) + np.random.default_rng(seed).normal(0, 5, 48), index=idx)
        adjusted = detect_anomalies(y, "M", "Medium", ["residual_z"])
        raw = detect_anomalies(y, "M", "High", ["raw_z"])
        adj_flags.append(adjusted.n_anomalies)
        peak_flags += int(adjusted.anomalies["Date"].dt.month.isin([11, 12]).sum()) if adjusted.n_anomalies else 0
        raw_peak_hits.append(int(raw.anomalies["Date"].dt.month.isin([11, 12]).sum()))
    assert peak_flags == 0                       # a seasonal peak is never reported as an anomaly
    assert np.mean(adj_flags) < 1.0              # only occasional chance flags in pure noise
    assert min(raw_peak_hits) >= 4               # whereas the raw Z-score always reports the peaks


def test_results_come_from_the_active_data_not_fixed_outputs(injected, sample_ds):
    other = aggregate_series(sample_ds.clean, "M")[0]
    a, b = detect_anomalies(injected, "M"), detect_anomalies(other, "M")
    assert set(a.anomalies["Date"]) != set(b.anomalies["Date"])
    assert a.frame["Actual"].tolist() == pytest.approx(injected.tolist())


def test_too_short_or_constant_series_give_clear_errors():
    short = pd.Series(np.arange(8.0), index=pd.date_range("2020-01-01", periods=8, freq="MS"))
    with pytest.raises(AnomalyError, match="At least"):
        detect_anomalies(short, "M")
    const = pd.Series(np.ones(30), index=pd.date_range("2020-01-01", periods=30, freq="MS"))
    with pytest.raises(AnomalyError, match="constant"):
        detect_anomalies(const, "M")


def test_clean_data_does_not_invent_anomalies_with_isolation_forest():
    idx = pd.date_range("2019-01-01", periods=48, freq="MS")
    y = pd.Series(1000 + np.random.default_rng(5).normal(0, 3, 48), index=idx)
    assert detect_anomalies(y, "M", "High", ["iforest"]).n_anomalies <= 2


def test_daily_series_and_deterministic_output():
    s = aggregate_series(build("daily_store_profit.csv").clean, "D")[0]
    r1, r2 = detect_anomalies(s, "D", "Medium"), detect_anomalies(s, "D", "Medium")
    assert r1.pct < 12 and r1.anomalies["Date"].tolist() == r2.anomalies["Date"].tolist()
