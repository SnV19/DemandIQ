"""Access to analysis results stored in the session - only returned when they match the CURRENT data selection."""
from __future__ import annotations

import streamlit as st

from . import cached
from .forecasting import MODELS, prophet_available
from .pipeline import default_forecast_cfg
from .preprocessing import aggregate_series
from .utils import stable_hash


def current_forecast(ctx):
    res = st.session_state.get("res_forecast")
    if not res or res.get("err") or res.get("bundle") is None:
        return None
    return res["bundle"] if res["sig"] == stable_hash({"filter": ctx.filter_sig, "cfg": res["cfg"]}) else None


def current_anomalies(ctx):
    res = st.session_state.get("res_anomaly")
    return res["res"] if res and res.get("sig") == ctx.filter_sig and res.get("res") is not None else None


def current_segments(ctx) -> dict:
    out = {}
    for ent in ("Product", "Customer"):
        r = st.session_state.get(f"res_seg_{ent}")
        if r and r.get("sig") == ctx.filter_sig and r.get("res") is not None:
            out[ent] = r["res"]
    return out


def run_defaults(ctx) -> dict:
    """Run (cached) default analyses for anything not yet computed for the current selection. Returns error messages."""
    df, errors = ctx.df, {}
    if current_forecast(ctx) is None:
        cfg = default_forecast_cfg([m for m in MODELS if m != "Prophet" or prophet_available()])
        bundle, err = cached.forecast(df, cfg)
        if bundle is not None:
            st.session_state["res_forecast"] = {"sig": stable_hash({"filter": ctx.filter_sig, "cfg": cfg}), "bundle": bundle, "err": None, "cfg": cfg}
        else:
            errors["forecast"] = err
    if current_anomalies(ctx) is None:
        y, _ = aggregate_series(df, "M", "Sales", fill="zero", trim_partial=True)
        res, err = cached.anomalies(y, "M", "Medium", ("residual_z", "iforest"))
        if res is not None:
            st.session_state["res_anomaly"] = {"sig": ctx.filter_sig, "freq": "M", "sens": "Medium", "methods": ["residual_z", "iforest"], "res": res}
        else:
            errors["anomaly"] = err
    for ent in ("Product", "Customer"):
        if ent not in df.columns:
            continue
        stored = st.session_state.get(f"res_seg_{ent}")
        if stored is None or stored.get("sig") != ctx.filter_sig:
            seg, err = cached.segmentation(df, ent, None)
            st.session_state[f"res_seg_{ent}"] = {"sig": ctx.filter_sig, "res": seg}
            if seg is None:
                errors[ent] = err
    return errors
