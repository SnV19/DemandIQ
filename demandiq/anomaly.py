"""Anomaly detection on the sales time series.

Primary methods work on the *residual* after removing trend and seasonality (robust regression baseline), so that normal seasonal
peaks (e.g. every November) are not reported as anomalies. A raw Z-score baseline is available for comparison.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .utils import SEASON_PERIOD

METHODS = {
    "residual_z": "Residual Z-score (seasonality-adjusted)",
    "iforest": "Isolation Forest (on residuals)",
    "raw_z": "Raw Z-score (baseline, ignores seasonality)",
}
SENSITIVITY = {
    # robust-z threshold, raw-z threshold, Isolation Forest contamination
    "Low": {"resid_z": 3.5, "raw_z": 3.0, "contamination": 0.02, "desc": "Strict - only very large deviations are flagged."},
    "Medium": {"resid_z": 3.0, "raw_z": 2.5, "contamination": 0.05, "desc": "Balanced - clear deviations from the expected pattern."},
    "High": {"resid_z": 2.5, "raw_z": 2.0, "contamination": 0.10, "desc": "Sensitive - also flags moderate deviations (more false alarms)."},
}
MIN_POINTS = 12


class AnomalyError(Exception):
    pass


@dataclass
class AnomalyResult:
    freq: str
    sensitivity: str
    methods: list[str]
    baseline_kind: str                 # description of how the expected level was estimated
    frame: pd.DataFrame                # all periods with expected, residual, z and flags
    anomalies: pd.DataFrame            # flagged periods only
    params: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def n_anomalies(self) -> int:
        return len(self.anomalies)

    @property
    def pct(self) -> float:
        return 100 * self.n_anomalies / max(len(self.frame), 1)


def _design_matrix(y: pd.Series, freq: str) -> tuple[pd.DataFrame, str]:
    """Trend + seasonal effects design matrix for the expected-level model."""
    n = len(y)
    idx = y.index
    t = np.arange(n) / max(n - 1, 1)
    cols: dict[str, np.ndarray] = {"const": np.ones(n), "trend": t}
    m = SEASON_PERIOD[freq]
    parts = ["linear trend"]
    if n >= 5 * m:
        cols["trend2"] = t ** 2
        parts[0] = "quadratic trend"
    seasonal_labels = []
    if freq == "M" and n >= 2 * 12:
        phase = idx.month.to_numpy()
        seasonal_labels.append("month-of-year")
    elif freq == "D" and n >= 2 * 7:
        phase = idx.dayofweek.to_numpy()
        seasonal_labels.append("day-of-week")
    else:
        phase = None
    if phase is not None:
        for v in np.unique(phase)[1:]:
            cols[f"s{v}"] = (phase == v).astype(float)
    if freq in ("D", "W") and n >= (730 if freq == "D" else 104):
        for v in np.unique(idx.month)[1:]:
            cols[f"mo{v}"] = (idx.month.to_numpy() == v).astype(float)
        seasonal_labels.append("month-of-year")
    if seasonal_labels:
        parts.append(" + ".join(dict.fromkeys(seasonal_labels)) + " effects")
    kind = "robust regression (" + " + ".join(parts) + ")"
    if not seasonal_labels:
        kind += " - too little history to estimate seasonality"
    return pd.DataFrame(cols, index=idx), kind


def _baseline(y: pd.Series, freq: str) -> tuple[pd.Series, str, int]:
    """Expected level = trend + seasonal effects, fitted robustly (Huber) so anomalies do not bend the baseline."""
    import statsmodels.api as sm

    X, kind = _design_matrix(y, freq)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.RLM(y.to_numpy(), X.to_numpy(), M=sm.robust.norms.HuberT()).fit()
    return pd.Series(X.to_numpy() @ fit.params, index=y.index), kind, X.shape[1]


def _robust_z(r: pd.Series, n_params: int) -> pd.Series:
    """z-score of residuals using a trimmed standard deviation.

    1. A provisional MAD-based scale identifies obvious outliers; 2. the standard deviation of the remaining residuals gives a stable
    scale that is not inflated (masked) by the anomalies themselves; 3. the scale is corrected for the degrees of freedom used by
    the fitted baseline (residuals of a fitted model are smaller than the true noise). In simulations this keeps false alarms close
    to the statistical expectation while still detecting genuine anomalies.
    """
    n = len(r)
    dof = np.sqrt(max(1 - n_params / n, 0.3))
    med = r.median()
    mad = 1.4826 * (r - med).abs().median() / dof
    keep = (r - med).abs() <= 3 * mad if mad > 0 else pd.Series(True, index=r.index)
    sd = float(r[keep].std(ddof=0))
    if not sd > 0:
        sd = float(r.std(ddof=0))
    if not sd > 0:
        return r * 0.0
    return (r - med) / (sd / dof)


def detect_anomalies(y: pd.Series, freq: str, sensitivity: str = "Medium", methods: list[str] | None = None, random_state: int = 42) -> AnomalyResult:
    if len(y) < MIN_POINTS:
        raise AnomalyError(f"At least {MIN_POINTS} periods are needed for anomaly detection; only {len(y)} are available. Try a finer frequency (e.g. weekly or daily).")
    if y.nunique() < 3:
        raise AnomalyError("The series is (almost) constant, so no meaningful anomalies can be detected.")
    methods = methods or ["residual_z", "iforest"]
    cfg = SENSITIVITY[sensitivity]
    # Heavily right-skewed, non-negative series (typical for daily sales) are modelled on a log scale so that a few
    # large values do not dominate the residual spread. Reported values stay in the original units.
    use_log = bool((y >= 0).all() and abs(float(y.skew())) > 1.0)
    yt = np.log1p(y) if use_log else y
    expected_t, kind, n_params = _baseline(yt, freq)
    resid_t = yt - expected_t
    rz = _robust_z(resid_t, n_params)
    expected = pd.Series(np.expm1(expected_t), index=y.index) if use_log else expected_t
    if use_log:
        kind += "; fitted on a log scale because the series is strongly skewed"
    resid = y - expected
    raw_z = (y - y.mean()) / (y.std(ddof=0) or 1.0)

    frame = pd.DataFrame({"Date": y.index, "Actual": y.to_numpy(), "Expected": expected.to_numpy(), "Residual": resid.to_numpy(),
                          "Deviation %": np.where(expected.abs() > 1e-9, resid / expected.abs() * 100, np.nan),
                          "Robust Z": rz.to_numpy(), "Raw Z": raw_z.to_numpy()})
    frame["flag_residual_z"] = frame["Robust Z"].abs() > cfg["resid_z"]
    n_season_free = "too little history" in kind
    frame["flag_raw_z"] = frame["Raw Z"].abs() > cfg["raw_z"]
    feats = np.column_stack([resid_t.to_numpy(), np.nan_to_num(frame["Deviation %"].to_numpy(), nan=0.0)])
    iso = IsolationForest(n_estimators=200, contamination=cfg["contamination"], random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        iso_flag = iso.fit_predict(StandardScaler().fit_transform(feats)) == -1
    # Isolation Forest labels ~`contamination` of the points as outliers by construction. To avoid inventing
    # anomalies in clean data, a point must also deviate materially (|robust z| >= 2) from the expected level.
    frame["flag_iforest"] = iso_flag & (frame["Robust Z"].abs() >= 2.0)

    used = {"residual_z": "flag_residual_z", "iforest": "flag_iforest", "raw_z": "flag_raw_z"}
    flagged = np.zeros(len(frame), dtype=bool)
    names = []
    for i in range(len(frame)):
        hit = [METHODS[m].split(" (")[0] for m in methods if frame.loc[i, used[m]]]
        names.append(", ".join(hit))
        flagged[i] = bool(hit)
    frame["Methods"], frame["Is Anomaly"] = names, flagged
    frame["Direction"] = np.where(frame["Residual"] >= 0, "Spike", "Drop")
    frame["Severity"] = pd.cut(frame["Robust Z"].abs(), [-1, cfg["resid_z"], cfg["resid_z"] + 1.5, np.inf], labels=["Mild", "Moderate", "Strong"]).astype(str)
    frame["Reason"] = [_reason(r, cfg, kind, methods) for _, r in frame.iterrows()]
    anomalies = frame[frame["Is Anomaly"]].sort_values("Robust Z", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    notes = ["An anomaly is an unusual observation relative to the expected pattern - not automatically an error, fraud or a business problem. It is a prompt to investigate."]
    notes.append(f"Expected level estimated with {kind}.")
    notes.append("Isolation Forest flags roughly the chosen share of points by design, so DemandIQ only reports its flags when the point also deviates by at least 2 robust standard deviations from the expected level.")
    if n_season_free:
        notes.append("There is not enough history to estimate seasonality, so normal seasonal peaks may be flagged as anomalies.")
    return AnomalyResult(freq, sensitivity, methods, kind, frame, anomalies, params=cfg, notes=notes)


def _reason(row: pd.Series, cfg: dict, kind: str, methods: list[str]) -> str:
    if not row["Is Anomaly"]:
        return ""
    direction = "above" if row["Residual"] > 0 else "below"
    dev = row["Deviation %"]
    dev_txt = f"{abs(dev):.0f}% " if np.isfinite(dev) else ""
    base = f"Sales were {dev_txt}{direction} the expected level ({row['Expected']:,.0f}); {abs(row['Robust Z']):.1f} standard deviations from normal."
    if row["Methods"] == "Raw Z-score":
        return (f"Unusually {'high' if row['Residual'] > 0 else 'low'} compared with the overall average, but within the normal range once trend/seasonality "
                f"are considered (robust z = {row['Robust Z']:.1f}) - likely a seasonal pattern rather than a true anomaly.")
    return f"{base} Flagged by: {row['Methods']}."
