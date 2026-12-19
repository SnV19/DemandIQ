"""Anomaly detection on the (seasonality-adjusted) sales series."""
from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demandiq import cached, ui
from demandiq.anomaly import METHODS, SENSITIVITY
from demandiq.preprocessing import aggregate_series
from demandiq.reporting import to_csv_bytes, to_excel_bytes
from demandiq.utils import FREQ_LABELS, fmt_money

ds = ui.require_dataset()
ctx = ui.sidebar_filters(ds, with_freq=False)
df, cur = ctx.df, ds.currency
ui.page_header("Anomaly Detection", "Find periods where sales behaved unusually compared with the expected trend and seasonal pattern.")
ui.banner(ds, df, ctx.filters_text)

with st.container(border=True):
    c1, c2, c3 = st.columns([1.3, 1.4, 2])
    with c1:
        freq = ui.sticky(st.segmented_control, "Frequency", "an_freq", default="M", options=["D", "W", "M"], format_func=lambda x: FREQ_LABELS[x]) or "M"
    with c2:
        sens = ui.sticky(st.select_slider, "Sensitivity", "an_sens", default="Medium", options=list(SENSITIVITY),
                         help="Low flags only very large deviations; High also flags moderate ones (more false alarms).")
        st.caption(SENSITIVITY[sens]["desc"])
    with c3:
        methods = ui.sticky(st.multiselect, "Detection methods", "an_methods", default=["residual_z", "iforest"], options=list(METHODS), format_func=lambda m: METHODS[m])
    cfg = SENSITIVITY[sens]
    st.caption(f"Parameters at {sens.lower()} sensitivity: residual |robust z| > {cfg['resid_z']}, raw |z| > {cfg['raw_z']}, Isolation Forest contamination {cfg['contamination']:.0%} (a flag also needs |robust z| >= 2).")

if not methods:
    ui.empty_state("Select at least one detection method")
    st.stop()

y, info = aggregate_series(df, freq, "Sales", fill="zero", trim_partial=True)
res, err = cached.anomalies(y, freq, sens, tuple(methods))
if err:
    st.error(err, icon=":material/error:")
    st.stop()
st.session_state["res_anomaly"] = {"sig": ctx.filter_sig, "freq": freq, "sens": sens, "methods": list(methods), "res": res}

f, a = res.frame, res.anomalies
ui.kpi_cards([
    {"label": "Anomalies found", "value": f"{res.n_anomalies}", "sub": f"of {len(f)} {FREQ_LABELS[freq].lower()} periods"},
    {"label": "Anomaly rate", "value": f"{res.pct:.1f}%"},
    {"label": "Spikes", "value": f"{int((a['Direction'] == 'Spike').sum()) if len(a) else 0}"},
    {"label": "Drops", "value": f"{int((a['Direction'] == 'Drop').sum()) if len(a) else 0}"},
    {"label": "Baseline", "value": "Trend + season", "sub": res.baseline_kind.split("(")[0].strip(), "help": res.baseline_kind},
])
for n in info.notes:
    st.caption(n)

ui.section("Sales with detected anomalies", "The dashed line is the expected level (trend + seasonality). Red markers are flagged periods.")
fig = go.Figure()
fig.add_trace(go.Scatter(x=f["Date"], y=f["Actual"], name="Actual sales", mode="lines", line=dict(color=ui.PALETTE[0], width=2)))
fig.add_trace(go.Scatter(x=f["Date"], y=f["Expected"], name="Expected level", mode="lines", line=dict(color=ui.MUTED, width=1.4, dash="dash")))
if len(a):
    fig.add_trace(go.Scatter(x=a["Date"], y=a["Actual"], name="Anomaly", mode="markers", marker=dict(color="#EF4444", size=11, line=dict(color="#fff", width=1.2), symbol="circle"),
                             customdata=np.stack([a["Expected"], a["Deviation %"].fillna(0), a["Methods"]], axis=1),
                             hovertemplate="%{x|%d %b %Y}<br>Actual: " + cur + "%{y:,.0f}<br>Expected: " + cur + "%{customdata[0]:,.0f}<br>Deviation: %{customdata[1]:+.0f}%<br>%{customdata[2]}<extra>Anomaly</extra>"))
fig.update_layout(legend=dict(orientation="h", y=1.12, x=0), yaxis_title=None)
ui.plot(fig, key="an_chart", height=400)

ui.section("Anomaly details", "Sorted by how far each period is from the expected level.")
if len(a):
    out = a[["Date", "Actual", "Expected", "Residual", "Deviation %", "Robust Z", "Direction", "Severity", "Methods", "Reason"]].rename(columns={"Residual": "Deviation (amount)", "Robust Z": "Robust z-score"})
    st.dataframe(out.style.format({"Actual": "{:,.0f}", "Expected": "{:,.0f}", "Deviation (amount)": "{:+,.0f}", "Deviation %": "{:+.1f}", "Robust z-score": "{:+.1f}"}, na_rep="n/a"),
                 width="stretch", hide_index=True, column_config={"Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"), "Reason": st.column_config.TextColumn("Why it was flagged", width="large")})
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download CSV", to_csv_bytes(out), "demandiq_anomalies.csv", "text/csv", width="stretch", key="dl_an_csv")
    d2.download_button("Download Excel", to_excel_bytes({"Anomalies": out, "All periods": f}), "demandiq_anomalies.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", key="dl_an_xlsx")
else:
    st.success("No anomalies were detected at this sensitivity. Try a higher sensitivity or a finer frequency.", icon=":material/check_circle:")

c1, c2 = st.columns(2, gap="large")
with c1:
    ui.section("Deviation from expected")
    fig = go.Figure(go.Bar(x=f["Date"], y=f["Robust Z"], marker_color=np.where(f["Is Anomaly"], "#EF4444", ui.PALETTE[0]), hovertemplate="%{x|%d %b %Y}<br>robust z %{y:+.1f}<extra></extra>"))
    fig.add_hline(y=cfg["resid_z"], line_dash="dot", line_color=ui.MUTED)
    fig.add_hline(y=-cfg["resid_z"], line_dash="dot", line_color=ui.MUTED)
    fig.update_layout(yaxis_title="robust z-score", xaxis_title=None)
    ui.plot(fig, key="an_z", height=300)
with c2:
    ui.section("Why seasonality adjustment matters")
    raw_hits, adj_hits = int(f["flag_raw_z"].sum()), int(f["flag_residual_z"].sum())
    both = int((f["flag_raw_z"] & f["flag_residual_z"]).sum())
    fig = px.bar(x=["Raw Z-score (ignores seasonality)", "Residual Z-score (adjusted)", "Flagged by both"], y=[raw_hits, adj_hits, both])
    fig.update_traces(marker_color=[ui.PALETTE[2], ui.PALETTE[0], ui.PALETTE[1]])
    fig.update_layout(xaxis_title=None, yaxis_title="periods flagged", yaxis=dict(dtick=1, rangemode="tozero"))
    ui.plot(fig, key="an_cmp", height=300)
    st.caption("A raw Z-score compares each period with the overall average, so normal seasonal peaks look unusual. The residual-based methods first remove trend and seasonality.")

with st.expander("How to read this (and what an anomaly is not)"):
    for n in res.notes:
        st.markdown(f"- {n}")
    st.markdown("- **Severity** uses the robust z-score: Mild (just past the threshold), Moderate (1.5 above it), Strong (beyond that).")
