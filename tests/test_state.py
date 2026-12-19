"""Session-state transitions (what the sidebar buttons call), run inside a real Streamlit script context."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import build, ROOT


def _script():
    import streamlit as st

    from demandiq import state

    cmd = st.session_state.get("_cmd")
    if cmd == "sample":
        state.activate("sample")
    elif cmd == "upload":
        state.activate("upload", st.session_state["_ds"])
    elif cmd == "back":
        state.activate("upload", st.session_state["ds_upload"])
    elif cmd == "reset":
        state.reset_all()


def step(at, cmd, **extra):
    at.session_state["_cmd"] = cmd
    for k, v in extra.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


RESULT_KEYS = ["res_forecast", "res_anomaly", "res_seg_Product", "res_report", "s_f_Category", "w_f_Category", "s_fc_target", "w_fc_h_M", "flt_x"]


@pytest.fixture()
def at():
    t = AppTest.from_function(_script, default_timeout=120)
    t.run()
    return t


def fill(at):
    for k in RESULT_KEYS:
        at.session_state[k] = "old"


def present(at):
    return [k for k in RESULT_KEYS if k in at.session_state]


def test_switch_sample_to_upload_to_sample_and_back(at):
    other = build("renamed_columns.csv")
    step(at, "sample")
    assert at.session_state["active_source"] == "sample"
    fill(at)
    step(at, "sample")                                                  # re-activating the SAME dataset keeps its results
    assert present(at) == RESULT_KEYS
    step(at, "upload", _ds=other)                                       # different dataset: everything derived from the old one is purged
    assert at.session_state["active_source"] == "upload" and present(at) == []
    assert at.session_state["ds_sample"].name.startswith("Superstore") and at.session_state["ds_upload"].uid == other.uid
    fill(at)
    step(at, "sample")                                                  # back to the sample: purged again, upload slot untouched
    assert at.session_state["active_source"] == "sample" and present(at) == [] and at.session_state["ds_upload"].uid == other.uid
    fill(at)
    step(at, "back")
    assert at.session_state["active_source"] == "upload" and present(at) == []


def test_reset_forgets_every_dataset_and_setting(at):
    step(at, "sample")
    step(at, "upload", _ds=build("minimal_date_amount.csv"))
    fill(at)
    step(at, "reset")
    assert not [k for k in at.session_state.keys() if not k.startswith("_")]


def test_sample_dataset_object_is_not_shared_between_sessions():
    a, b = AppTest.from_function(_script), AppTest.from_function(_script)
    for t in (a, b):
        t.session_state["_cmd"] = "sample"
        t.run()
    da, db = a.session_state["ds_sample"], b.session_state["ds_sample"]
    assert da.uid == db.uid and da is not db and da.clean is not db.clean
    da.clean.loc[0, "Sales"] = -1                                       # mutating one session never affects the other
    assert db.clean.loc[0, "Sales"] != -1
