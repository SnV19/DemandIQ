"""Streamlit caches for the expensive analyses.

Cache keys are the *contents* of the input data and the settings (Streamlit hashes DataFrames/Series by value),
so results of one dataset or filter selection can never be returned for another.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import pipeline
from .forecasting import ForecastError, forecast_future
from .segmentation import SegmentationError, abc_xyz


@st.cache_data(show_spinner=False, max_entries=12)
def forecast(df: pd.DataFrame, cfg: dict):
    return pipeline.safe_forecast(df, **cfg)


@st.cache_data(show_spinner=False, max_entries=24)
def future(y: pd.Series, model: str, freq: str, horizon: int, level: float, _bt, bt_key: str):
    try:
        return forecast_future(y, model, freq, horizon, level, _bt), None
    except ForecastError as exc:
        return None, str(exc)


@st.cache_data(show_spinner=False, max_entries=24)
def anomalies(y: pd.Series, freq: str, sensitivity: str, methods: tuple):
    return pipeline.safe_anomalies(y, freq, sensitivity, list(methods))


@st.cache_data(show_spinner=False, max_entries=12)
def segmentation(df: pd.DataFrame, entity: str, k: int | None):
    return pipeline.safe_segment(df, entity, k)


@st.cache_data(show_spinner=False, max_entries=12)
def abc(df: pd.DataFrame, entity: str):
    try:
        return abc_xyz(df, entity), None
    except SegmentationError as exc:
        return None, str(exc)
