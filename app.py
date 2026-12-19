"""DemandIQ - entry point: page config, global styling, navigation and the dataset control panel."""
from __future__ import annotations

import streamlit as st

from demandiq import state, ui
from demandiq.utils import ASSETS

st.set_page_config(page_title="DemandIQ", page_icon=str(ASSETS / "logo" / "demandiq_icon.svg"), layout="wide", initial_sidebar_state="expanded")
ui.setup()
try:
    st.logo(str(ASSETS / "logo" / "demandiq_logo.svg"), icon_image=str(ASSETS / "logo" / "demandiq_icon.svg"), size="large")
except Exception:  # noqa: BLE001 - logo is cosmetic, never block the app
    pass

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("pages/upload.py", title="Data Upload & Configuration", icon=":material/upload_file:"),
    st.Page("pages/analytics.py", title="Sales Analytics", icon=":material/insights:"),
    st.Page("pages/forecasting.py", title="Sales Forecasting", icon=":material/trending_up:"),
    st.Page("pages/anomalies.py", title="Anomaly Detection", icon=":material/crisis_alert:"),
    st.Page("pages/segmentation.py", title="Demand Segmentation", icon=":material/hub:"),
    st.Page("pages/insights.py", title="Business Insights", icon=":material/lightbulb:"),
    st.Page("pages/explorer.py", title="Data Explorer", icon=":material/table_view:"),
]
nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    ds = state.get_dataset()
    st.markdown("##### Active dataset")
    if ds is None:
        st.caption("None selected yet.")
    else:
        kind = "Sample" if ds.source == "sample" else "Uploaded"
        st.markdown(f"**{ds.name}**  \n<span class='diq-note'>{kind} · {ds.prepared.n_clean:,} rows</span>", unsafe_allow_html=True)
    a, b = st.columns(2)
    if a.button("Upload new", width="stretch", key="sb_upload", help="Upload a different CSV or Excel file"):
        st.switch_page("pages/upload.py")
    if b.button("Use sample", width="stretch", key="sb_sample", help="Switch to the built-in Superstore dataset",
                disabled=ds is not None and ds.source == "sample"):
        with st.spinner("Loading sample dataset..."):
            state.activate("sample")
        st.rerun()
    if ds is not None and ds.source == "sample" and st.session_state.get(state.SLOT["upload"]) is not None:
        if st.button("Back to my upload", width="stretch", key="sb_back"):
            state.activate("upload", st.session_state[state.SLOT["upload"]])
            st.rerun()
    c, d = st.columns(2)
    if c.button("Overview", width="stretch", key="sb_home"):
        st.switch_page("pages/overview.py")
    if d.button("Reset", width="stretch", key="sb_reset", help="Forget all datasets, settings and results of this session"):
        state.reset_all()
        st.switch_page("pages/overview.py")  # back to the landing page
    st.divider()

nav.run()
