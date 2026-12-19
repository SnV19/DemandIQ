"""Feature construction for the machine-learning forecaster."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_CANDIDATES = {"M": [1, 2, 3, 6, 12], "W": [1, 2, 3, 4, 8, 13, 26, 52], "D": [1, 2, 3, 7, 14, 21, 28]}
ROLL_WINDOW = {"M": 3, "W": 4, "D": 7}
MIN_TRAIN_ROWS = 12


def choose_lags(n_obs: int, freq: str) -> list[int]:
    """Keep only lags that leave at least MIN_TRAIN_ROWS training rows."""
    lags = [lag for lag in LAG_CANDIDATES[freq] if n_obs - lag >= MIN_TRAIN_ROWS]
    return lags or [1]


def calendar_features(index: pd.DatetimeIndex, freq: str) -> pd.DataFrame:
    if freq == "M":
        return pd.DataFrame({"month": index.month, "quarter": index.quarter}, index=index)
    if freq == "W":
        return pd.DataFrame({"week": index.isocalendar().week.astype(int).to_numpy(), "month": index.month}, index=index)
    return pd.DataFrame({"dow": index.dayofweek, "dom": index.day, "month": index.month}, index=index)


def build_xy(z: pd.Series, lags: list[int], freq: str) -> tuple[pd.DataFrame, pd.Series]:
    """Supervised table: each row uses ONLY values strictly before its own date (shifted lags)."""
    X = calendar_features(z.index, freq)
    for lag in lags:
        X[f"lag_{lag}"] = z.shift(lag)
    w = ROLL_WINDOW[freq]
    X[f"roll_{w}"] = z.shift(1).rolling(w).mean()
    mask = X.notna().all(axis=1)
    return X.loc[mask], z.loc[mask]


def feature_row(hist: list[float], date: pd.Timestamp, freq: str, lags: list[int], columns: list[str]) -> pd.DataFrame:
    """Features for ONE future date built from the (possibly predicted) history - recursive forecasting."""
    cal = calendar_features(pd.DatetimeIndex([date]), freq).iloc[0].to_dict()
    row = dict(cal)
    for lag in lags:
        row[f"lag_{lag}"] = hist[-lag]
    w = ROLL_WINDOW[freq]
    row[f"roll_{w}"] = float(np.mean(hist[-w:]))
    return pd.DataFrame([row])[columns]
