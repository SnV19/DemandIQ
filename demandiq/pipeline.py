"""Orchestration: build a Dataset from raw data and run the analysis modules with consistent settings."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .anomaly import AnomalyError, AnomalyResult, detect_anomalies
from .forecasting import (BacktestResult, ForecastError, FutureForecast, forecast_future, rolling_origin_backtest,
                          target_series)
from .ingest import read_table
from .preprocessing import DEFAULT_OPTIONS, PreparedData, SeriesInfo, prepare
from .schema import detect_mapping, suggestions_to_mapping
from .segmentation import SegmentationError, SegmentationResult, segment
from .utils import SAMPLE_PATH, file_hash, get_logger, stable_hash
from .validation import QualityReport, assess_quality

log = get_logger("pipeline")


@dataclass
class Dataset:
    uid: str
    name: str
    source: str                       # "sample" | "upload"
    raw: pd.DataFrame                 # original data, never modified
    mapping: dict[str, str | None]
    options: dict
    prepared: PreparedData
    quality: QualityReport

    @property
    def clean(self) -> pd.DataFrame:
        return self.prepared.clean

    @property
    def removed(self) -> pd.DataFrame:
        return self.prepared.removed

    @property
    def currency(self) -> str:
        return self.options.get("currency", "")


def build_dataset(raw: pd.DataFrame, name: str, source: str, mapping: dict, options: dict | None, digest: str) -> Dataset:
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    quality = assess_quality(raw, mapping, opts["date_format"])
    prepared = prepare(raw, mapping, opts)
    if prepared.clean.empty:
        raise ValueError("No usable rows remain after cleaning. Check the date and sales column mapping and the date format.")
    uid = stable_hash({"digest": digest, "mapping": mapping, "options": opts, "source": source})
    log.info("Built dataset %s (%s): %d -> %d rows", name, source, prepared.n_raw, prepared.n_clean)
    return Dataset(uid, name, source, raw, mapping, opts, prepared, quality)


def load_sample() -> Dataset:
    data = SAMPLE_PATH.read_bytes()
    raw = read_table(data, SAMPLE_PATH.name)
    mapping = suggestions_to_mapping(detect_mapping(raw))
    return build_dataset(raw, "Superstore Sales (sample)", "sample", mapping, {"currency": "$"}, file_hash(data))


# ----------------------------------------------------------------------------- forecasting bundle
@dataclass
class ForecastBundle:
    y: pd.Series
    info: SeriesInfo
    bt: BacktestResult
    ff: FutureForecast
    config: dict = field(default_factory=dict)
    target_label: str = "Total sales"


def run_forecast(df: pd.DataFrame, freq: str = "M", horizon: int = 6, models: list[str] | None = None, n_folds: int = 6,
                 criterion: str = "WAPE", group_col: str | None = None, group_value: str | None = None,
                 fill: str = "zero", selected_model: str | None = None, level: float = 0.8) -> ForecastBundle:
    y, info = target_series(df, freq, group_col, group_value, fill)
    models = models or ["Naive", "Seasonal Naive", "SARIMA", "XGBoost", "Prophet"]
    bt_h = max(1, min(horizon, 6 if freq == "M" else 12 if freq == "W" else 14))  # evaluation horizon capped for stability
    bt = rolling_origin_backtest(y, freq, bt_h, models, n_folds, 1, criterion, level)
    model = selected_model if selected_model in bt.models_run else bt.recommended
    if model is None:
        raise ForecastError("No model could be selected - the backtest metric could not be computed.")
    ff = forecast_future(y, model, freq, horizon, level, bt)
    label = "Total sales" if not group_col else f"{group_col}: {group_value}"
    cfg = {"freq": freq, "horizon": horizon, "models": models, "n_folds": n_folds, "criterion": criterion, "target": label,
           "fill": fill, "level": level, "backtest_horizon": bt_h}
    return ForecastBundle(y, info, bt, ff, cfg, label)


def safe_forecast(df, **kw) -> tuple[ForecastBundle | None, str | None]:
    try:
        return run_forecast(df, **kw), None
    except ForecastError as exc:
        return None, str(exc)


def safe_anomalies(y: pd.Series, freq: str, sensitivity: str, methods: list[str]) -> tuple[AnomalyResult | None, str | None]:
    try:
        return detect_anomalies(y, freq, sensitivity, methods), None
    except AnomalyError as exc:
        return None, str(exc)


def safe_segment(df: pd.DataFrame, entity: str, k: int | None = None) -> tuple[SegmentationResult | None, str | None]:
    try:
        return segment(df, entity, k), None
    except SegmentationError as exc:
        return None, str(exc)


def default_forecast_cfg(available_models: list[str]) -> dict:
    """Settings used when an analysis is run automatically (insights, report)."""
    return dict(freq="M", horizon=6, models=list(available_models), n_folds=6, criterion="WAPE", group_col=None, group_value=None, fill="zero", level=0.8)
