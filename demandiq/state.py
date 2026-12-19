"""Streamlit session-state management: one active dataset, isolated sample/upload slots, no stale results."""
from __future__ import annotations

import streamlit as st

from .pipeline import Dataset, load_sample

ACTIVE = "active_source"
SLOT = {"sample": "ds_sample", "upload": "ds_upload"}
# Session keys that belong to ONE dataset and must be cleared whenever the active dataset changes.
PURGE_PREFIXES = ("res_", "s_", "w_", "flt_", "map_", "ab_")
STAGING_PREFIXES = ("upl_",)


@st.cache_data(show_spinner=False)
def _sample_cached() -> Dataset:
    return load_sample()  # cache_data hands every session its own copy


def get_dataset() -> Dataset | None:
    src = st.session_state.get(ACTIVE)
    return st.session_state.get(SLOT[src]) if src in SLOT else None


def purge_analysis_state() -> None:
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(PURGE_PREFIXES):
            del st.session_state[k]


def clear_staging() -> None:
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and k.startswith(STAGING_PREFIXES):
            del st.session_state[k]


def activate(source: str, ds: Dataset | None = None) -> Dataset:
    """Make `source` ('sample' or 'upload') the active dataset. Results of the previous dataset are discarded."""
    if source == "sample" and ds is None:
        ds = st.session_state.get(SLOT["sample"]) or _sample_cached()
    if ds is None:
        raise ValueError("No dataset supplied for activation.")
    previous = get_dataset()
    st.session_state[SLOT[source]] = ds
    st.session_state[ACTIVE] = source
    if previous is None or previous.uid != ds.uid:
        purge_analysis_state()
    return ds


def reset_all() -> None:
    """Forget every dataset, setting and result of this session."""
    for k in list(st.session_state.keys()):
        del st.session_state[k]
