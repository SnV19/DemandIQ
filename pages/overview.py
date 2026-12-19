"""Landing page (no dataset yet) and the Overview dashboard."""
from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demandiq import analytics as an
from demandiq import state, ui
from demandiq.utils import FREQ_LABELS, fmt_money


def landing() -> None:
    st.markdown(
        "<div class='diq-hero'><div class='t'>Demand<span>IQ</span></div><div class='s'>Turn Sales Data Into Smarter Decisions.</div>"
        "<div class='d'>Upload a sales file and DemandIQ checks your data, finds the right columns automatically, and builds interactive analytics, "
        "validated forecasts, anomaly detection, demand segments and plain-language business insights - all computed from your data, on the fly.</div></div>",
        unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("<div class='diq-card'><h4>Try the sample dataset</h4><p>Explore the full platform instantly with the built-in Superstore retail dataset "
                    "(about 9,800 orders, 2015-2018). It runs through exactly the same pipeline as your own data.</p></div>", unsafe_allow_html=True)
        if st.button("Explore sample data", type="primary", width="stretch", key="land_sample"):
            with st.spinner("Loading and processing the sample dataset..."):
                state.activate("sample")
            st.rerun()
    with c2:
        st.markdown("<div class='diq-card'><h4>Upload your own dataset</h4><p>Bring a CSV or Excel (.xlsx) sales file. You only need a <b>date</b> and a "
                    "<b>sales/revenue</b> column; product, category, region, customer, quantity and profit are optional and unlock more analysis.</p></div>", unsafe_allow_html=True)
        if st.button("Upload a file", width="stretch", key="land_upload"):
            st.switch_page("pages/upload.py")
    ui.section("What you get")
    feats = [("Data quality report", "Missing values, duplicates, invalid dates and every cleaning step explained."),
             ("Sales analytics", "Trends, seasonality, categories, regions, products, customers and profit."),
             ("Validated forecasting", "Baselines, SARIMA, XGBoost and optional Prophet, compared with rolling backtests."),
             ("Anomaly detection", "Seasonality-adjusted detection with adjustable sensitivity and explanations."),
             ("Demand segmentation", "KMeans with silhouette-chosen k, data-driven labels, RFM and ABC/XYZ."),
             ("Insights & reports", "Fact / interpretation / action insights, plus Excel, CSV and PDF exports.")]
    cols = st.columns(3)
    for i, (t, d) in enumerate(feats):
        cols[i % 3].markdown(f"<div class='diq-feat'><b>{t}</b><span>{d}</span></div>", unsafe_allow_html=True)
        if i % 3 == 2:
            cols = st.columns(3)
    st.markdown("")
    ui.note("Privacy: your file is analysed inside this app session only - it is not sent to any external service and is not stored on disk.")


ds = state.get_dataset()
if ds is None:
    landing()
    st.stop()

ctx = ui.sidebar_filters(ds)
df, cur = ctx.df, ds.currency
ui.page_header("Overview", "A quick, filter-aware understanding of the active dataset.")
ui.banner(ds, df, ctx.filters_text)
ui.kpi_cards(an.kpis(df, cur))

series, notes = an.sales_series(df, ctx.freq)
left, right = st.columns([2, 1], gap="large")
with left:
    ui.section("Sales trend", f"{FREQ_LABELS[ctx.freq]} sales with a rolling average.")
    g = an.growth_table(series, ctx.freq)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["Date"], y=g["Sales"], mode="lines", name="Sales", line=dict(width=2, color=ui.PALETTE[0]), fill="tozeroy", fillcolor="rgba(59,130,246,0.08)",
                             hovertemplate="%{x|%d %b %Y}<br>Sales: " + cur + "%{y:,.0f}<extra></extra>"))
    roll_col = [c for c in g.columns if c.startswith("Rolling")][0]
    fig.add_trace(go.Scatter(x=g["Date"], y=g[roll_col], mode="lines", name=roll_col, line=dict(width=1.6, dash="dash", color=ui.PALETTE[2])))
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0), yaxis_title=None, xaxis_title=None)
    ui.plot(fig, key="ov_trend", height=340)
    if len(series) and (series.iloc[-1] == 0 or len(notes)):
        ui.note("; ".join(notes))
with right:
    if an.has(df, "Category"):
        ui.section("Sales by category")
        c = an.contribution(df, "Category").head(10)
        fig = px.pie(c, names="Category", values="Sales", hole=0.62)
        fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>" + cur + "%{value:,.0f} (%{percent})<extra></extra>", marker=dict(line=dict(color="#0B1220", width=2)))
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.1))
        ui.plot(fig, key="ov_cat", height=340)
    else:
        ui.section("Sales by category")
        ui.empty_state("No category column", "Map a category column on the upload page to see this chart.")

c1, c2 = st.columns(2, gap="large")
with c1:
    ui.section("Sales by region")
    if an.has(df, "Region"):
        r = an.contribution(df, "Region").head(12)
        fig = px.bar(r, x="Sales", y="Region", orientation="h", text=r["Share %"].map(lambda v: f"{v:.1f}%"))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title=None, yaxis_title=None)
        fig.update_traces(marker_color=ui.PALETTE[1], hovertemplate="%{y}<br>" + cur + "%{x:,.0f}<extra></extra>")
        ui.plot(fig, key="ov_reg", height=330)
    else:
        ui.empty_state("No region column", "Regional comparisons are skipped for this dataset.")
with c2:
    ui.section("Top-performing products")
    if an.has(df, "Product"):
        p = an.top_items(df, "Product", "Sales", 8)
        p["Label"] = p["Product"].astype(str).str.slice(0, 38)
        fig = px.bar(p, x="Sales", y="Label", orientation="h", hover_name="Product")
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title=None, yaxis_title=None)
        fig.update_traces(marker_color=ui.PALETTE[0], hovertemplate="%{hovertext}<br>" + cur + "%{x:,.0f}<extra></extra>")
        ui.plot(fig, key="ov_prod", height=330)
    else:
        ui.empty_state("No product column", "Product analysis is skipped for this dataset.")

c3, c4 = st.columns(2, gap="large")
with c3:
    ui.section("Sales distribution", "Distribution of individual transaction values.")
    vals = df["Sales"]
    skewed = abs(float(vals.skew())) > 2 and (vals > 0).all()
    log_x = st.checkbox("Log scale", value=bool(skewed), key="ov_logx", help="Recommended when a few very large values dominate.")
    fig = px.histogram(df, x="Sales", nbins=50, log_x=log_x and bool((vals > 0).all()))
    fig.update_traces(marker_color=ui.PALETTE[3], hovertemplate="Sales %{x}<br>Transactions: %{y}<extra></extra>")
    fig.update_layout(xaxis_title=None, yaxis_title="Transactions", bargap=0.04)
    ui.plot(fig, key="ov_hist", height=300)
with c4:
    if an.has(df, "Profit"):
        ui.section("Profit analysis", "Profit and margin by category (or region).")
        col = "Category" if an.has(df, "Category") else ("Region" if an.has(df, "Region") else None)
        if col:
            pt = an.profit_by(df, col)
            fig = px.bar(pt.head(12), x=col, y="Profit", color="Margin %", color_continuous_scale=["#EF4444", "#F59E0B", "#14B8A6"])
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            ui.plot(fig, key="ov_profit", height=300)
        else:
            ui.empty_state("Profit available", f"Total profit: {fmt_money(float(df['Profit'].sum()), cur)}. Add a category or region column for a breakdown.")
    elif an.has(df, "Quantity"):
        ui.section("Quantity analysis", "Units sold over time.")
        q = df.set_index("Date")["Quantity"].resample({"D": "D", "W": "W-MON", "M": "MS"}[ctx.freq]).sum()
        fig = px.bar(x=q.index, y=q.values)
        fig.update_traces(marker_color=ui.PALETTE[5])
        fig.update_layout(xaxis_title=None, yaxis_title="Units")
        ui.plot(fig, key="ov_qty", height=300)
    else:
        ui.section("Profit / quantity analysis")
        ui.empty_state("No profit or quantity column", "Map these optional columns on the upload page to unlock profitability and volume analysis.")
if an.has(df, "Profit") and an.has(df, "Quantity"):
    ui.section("Quantity analysis", "Units sold over time.")
    q = df.set_index("Date")["Quantity"].resample({"D": "D", "W": "W-MON", "M": "MS"}[ctx.freq]).sum()
    fig = px.bar(x=q.index, y=q.values)
    fig.update_traces(marker_color=ui.PALETTE[5])
    fig.update_layout(xaxis_title=None, yaxis_title="Units")
    ui.plot(fig, key="ov_qty", height=280)
