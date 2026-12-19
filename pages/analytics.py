"""Deeper exploratory sales analytics."""
from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demandiq import analytics as an
from demandiq import ui
from demandiq.utils import FREQ_LABELS, fmt_money

ds = ui.require_dataset()
ctx = ui.sidebar_filters(ds)
df, cur, freq = ctx.df, ds.currency, ctx.freq
ui.page_header("Sales Analytics", "Explore how sales behave over time and across categories, products, regions and customers.")
ui.banner(ds, df, ctx.filters_text)

avail = an.available_fields(df)
tab_names = ["Time", "Categories", "Products", "Regions", "Customers", "Profitability", "Distributions"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))


def hbar(data, label_col, value_col, key, color, height=380, text=None):
    d = data.copy()
    d["_l"] = d[label_col].astype(str).str.slice(0, 45)
    fig = px.bar(d, x=value_col, y="_l", orientation="h", hover_name=label_col, text=text)
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title=None, yaxis_title=None)
    fig.update_traces(marker_color=color, hovertemplate="%{hovertext}<br>%{x:,.0f}<extra></extra>")
    ui.plot(fig, key=key, height=height)


# ----------------------------------------------------------------------------- Time
with tabs["Time"]:
    s, notes = an.sales_series(df, freq)
    g = an.growth_table(s, freq)
    ui.section(f"{FREQ_LABELS[freq]} sales", "Change the granularity in the sidebar. Rolling average smooths short-term noise.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["Date"], y=g["Sales"], name="Sales", mode="lines", line=dict(color=ui.PALETTE[0], width=2)))
    rc = [c for c in g.columns if c.startswith("Rolling")][0]
    fig.add_trace(go.Scatter(x=g["Date"], y=g[rc], name=rc, mode="lines", line=dict(color=ui.PALETTE[2], width=1.6, dash="dash")))
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=0))
    ui.plot(fig, key="an_time", height=340)
    if notes:
        ui.note("; ".join(notes))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("Growth rates", "Change versus the previous period and versus the same period one year earlier.")
        gc = g.dropna(subset=["Change vs prior period %"]).copy()
        raw = gc["Change vs prior period %"]
        cap = max(100.0, float(raw.abs().quantile(0.9)) * 1.5)  # a tiny starting base can give huge % changes that hide everything else
        gc["shown"] = raw.clip(-cap, cap)
        fig = go.Figure(go.Bar(x=gc["Date"], y=gc["shown"], customdata=raw, marker_color=np.where(raw >= 0, ui.PALETTE[1], "#EF4444"),
                               hovertemplate="%{x|%d %b %Y}<br>%{customdata:+.1f}%<extra></extra>"))
        fig.update_layout(yaxis_title="% vs prior period")
        if (raw.abs() > cap).any():
            st.caption(f"Bars are capped at +/-{cap:,.0f}% for readability; hover shows the true value.")
        ui.plot(fig, key="an_growth", height=300)
    with c2:
        yoy = an.year_over_year(an.sales_series(df, "M")[0])
        ui.section("Year-over-year comparison", "Monthly sales for each year (needs more than 12 months).")
        if yoy is not None:
            fig = go.Figure()
            for i, y in enumerate(yoy.columns):
                fig.add_trace(go.Scatter(x=yoy.index, y=yoy[y], name=str(y), mode="lines+markers", line=dict(color=ui.PALETTE[i % len(ui.PALETTE)])))
            fig.update_layout(xaxis=dict(tickmode="array", tickvals=list(range(1, 13)), ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]))
            ui.plot(fig, key="an_yoy", height=300)
        else:
            ui.empty_state("Not enough history", "Year-over-year comparison needs more than 12 months of data.")
    prof = an.seasonal_profile(df)
    ui.section("Seasonal pattern", "Average sales per calendar month, as an index (100 = average month). Uses complete months only.")
    if prof is not None:
        fig = px.bar(prof, x="Month name", y="Index vs overall (100 = average)")
        fig.update_traces(marker_color=np.where(prof["Index vs overall (100 = average)"] >= 100, ui.PALETTE[0], ui.PALETTE[3]), hovertemplate="%{x}: index %{y:.0f}<extra></extra>")
        fig.add_hline(y=100, line_dash="dot", line_color=ui.MUTED)
        fig.update_layout(xaxis_title=None, yaxis_title="Index")
        ui.plot(fig, key="an_season", height=300)
    else:
        ui.empty_state("Seasonality needs at least 24 months of data")
    with st.expander("Growth table"):
        ui.table(ui.rnd(g, 2), height=300)

# ----------------------------------------------------------------------------- Categories
with tabs["Categories"]:
    if not avail["Category"]:
        ui.empty_state("No category column mapped", "Map a category column on the upload page to unlock category analysis.")
    else:
        c = an.contribution(df, "Category")
        ui.section("Category contribution", "Share of total sales per category.")
        a, b = st.columns([1, 1], gap="large")
        with a:
            fig = px.pie(c.head(12), names="Category", values="Sales", hole=0.55)
            fig.update_traces(marker=dict(line=dict(color="#0B1220", width=2)))
            ui.plot(fig, key="cat_pie", height=340)
        with b:
            hbar(c.head(15), "Category", "Sales", "cat_bar", ui.PALETTE[0], 340, text=c.head(15)["Share %"].map(lambda v: f"{v:.1f}%"))
        ui.section("Category trends")
        gt = an.group_trend(df, "Category", freq, 8)
        fig = px.line(gt, x="Period", y="Sales", color="Category")
        ui.plot(fig, key="cat_trend", height=340)
        gr, basis = an.period_growth(df, "Category")
        ui.section("Best and weakest performers", f"Growth: {basis}.")
        if gr is not None and len(gr):
            gr = gr.copy()
            fig = px.bar(gr, x="Category", y="Growth %")
            fig.update_traces(marker_color=np.where(gr["Growth %"] >= 0, ui.PALETTE[1], "#EF4444"))
            ui.plot(fig, key="cat_growth", height=280)
            ui.table(ui.rnd(gr, 1))
        else:
            st.caption(basis)

# ----------------------------------------------------------------------------- Products
with tabs["Products"]:
    if not avail["Product"]:
        ui.empty_state("No product column mapped", "Map a product column to unlock product analysis.")
    else:
        n = st.slider("Number of products to show", 5, 30, 10, key="an_nprod")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            ui.section(f"Top {n} by sales")
            hbar(an.top_items(df, "Product", "Sales", n), "Product", "Sales", "prod_top", ui.PALETTE[0], 40 * n + 80)
        with c2:
            if avail["Quantity"]:
                ui.section(f"Top {n} by quantity")
                hbar(an.top_items(df, "Product", "Quantity", n), "Product", "Quantity", "prod_qty", ui.PALETTE[1], 40 * n + 80)
            else:
                ui.section(f"Lowest {n} by sales")
                hbar(an.top_items(df, "Product", "Sales", n, ascending=True), "Product", "Sales", "prod_low", ui.PALETTE[3], 40 * n + 80)
        if avail["Quantity"]:
            ui.section(f"Lowest {n} by sales")
            hbar(an.top_items(df, "Product", "Sales", n, ascending=True), "Product", "Sales", "prod_low", ui.PALETTE[3], 40 * n + 80)
        p = an.pareto(df, "Product")
        if p:
            ui.section("Product contribution", "Cumulative share of sales when products are ranked from best to worst (Pareto curve).")
            cc = an.contribution(df, "Product")
            cc["Rank %"] = np.arange(1, len(cc) + 1) / len(cc) * 100
            fig = px.area(cc, x="Rank %", y="Cumulative share %")
            fig.update_traces(line_color=ui.PALETTE[0], fillcolor="rgba(59,130,246,0.15)")
            fig.add_hline(y=80, line_dash="dot", line_color=ui.MUTED)
            fig.update_layout(xaxis_title="% of products (best first)", yaxis_title="% of total sales")
            ui.plot(fig, key="prod_pareto", height=300)
            st.caption(f"{p['n_for_80']:,} products ({p['pct_items_for_80']:.0f}%) generate 80% of sales.")
        ui.section("Product-level trend", "Pick products to compare over time.")
        top_names = an.top_items(df, "Product", "Sales", 50)["Product"].tolist()
        chosen = ui.sticky(st.multiselect, "Products", "an_prod_pick", default=top_names[:3], options=top_names, max_selections=6)
        if chosen:
            sub = df[df["Product"].isin(chosen)].copy()
            sub["Period"] = sub["Date"].dt.to_period({"M": "M", "W": "W-SUN", "D": "D"}[freq]).dt.start_time
            tr = sub.groupby(["Period", "Product"])["Sales"].sum().reset_index()
            fig = px.line(tr, x="Period", y="Sales", color="Product")
            fig.update_layout(legend=dict(orientation="h", y=-0.2))
            ui.plot(fig, key="prod_trend", height=340)

# ----------------------------------------------------------------------------- Regions
with tabs["Regions"]:
    if not avail["Region"]:
        ui.empty_state("No region/location column mapped", "Regional comparisons are skipped for this dataset.")
    else:
        r = an.contribution(df, "Region")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            ui.section("Sales by region")
            hbar(r.head(20), "Region", "Sales", "reg_bar", ui.PALETTE[1], 360, text=r.head(20)["Share %"].map(lambda v: f"{v:.1f}%"))
        with c2:
            ui.section("Regional growth")
            gr, basis = an.period_growth(df, "Region")
            if gr is not None and len(gr):
                fig = px.bar(gr, x="Region", y="Growth %")
                fig.update_traces(marker_color=np.where(gr["Growth %"] >= 0, ui.PALETTE[1], "#EF4444"))
                ui.plot(fig, key="reg_growth", height=360)
                st.caption(f"Growth: {basis}.")
            else:
                ui.empty_state(basis)
        ui.section("Regional trends")
        gt = an.group_trend(df, "Region", freq, 8)
        ui.plot(px.line(gt, x="Period", y="Sales", color="Region"), key="reg_trend", height=340)

# ----------------------------------------------------------------------------- Customers
with tabs["Customers"]:
    cs = an.customer_stats(df)
    if cs is None:
        ui.empty_state("No customer column mapped", "Map a customer column to unlock customer analysis.")
    else:
        ui.kpi_cards([
            {"label": "Unique customers", "value": f"{cs['n_customers']:,}"},
            {"label": "Repeat customers", "value": f"{cs['repeat_customers']:,}", "sub": f"{cs['repeat_rate']:.0f}% bought more than once"},
            {"label": "Avg spend / customer", "value": fmt_money(cs["avg_spend"], cur), "sub": f"median {fmt_money(cs['median_spend'], cur)}"},
            {"label": "Purchase frequency", "value": f"{cs['avg_orders']:.1f}", "sub": f"avg {cs['frequency_basis']} per customer"},
            {"label": "Top 10% share", "value": f"{cs['top10_share']:.0f}%", "sub": "of sales from top-decile customers"},
        ])
        c1, c2 = st.columns(2, gap="large")
        with c1:
            ui.section("Top customers by spend")
            t = cs["spend"].head(10).reset_index()
            t.columns = ["Customer", "Sales"]
            hbar(t, "Customer", "Sales", "cust_top", ui.PALETTE[0], 380)
        with c2:
            ui.section("Distribution of customer spend")
            fig = px.histogram(cs["spend"].rename("Spend").reset_index(), x="Spend", nbins=40)
            fig.update_traces(marker_color=ui.PALETTE[3])
            fig.update_layout(xaxis_title=None, yaxis_title="Customers")
            ui.plot(fig, key="cust_hist", height=380)
        ui.section("Customer contribution", "Cumulative share of sales by customers ranked from highest to lowest spend.")
        cum = (cs["spend"].cumsum() / cs["spend"].sum() * 100).reset_index(drop=True)
        fig = px.area(x=np.arange(1, len(cum) + 1) / len(cum) * 100, y=cum.values)
        fig.update_traces(line_color=ui.PALETTE[1], fillcolor="rgba(20,184,166,0.15)")
        fig.update_layout(xaxis_title="% of customers (best first)", yaxis_title="% of total sales")
        ui.plot(fig, key="cust_cum", height=280)

# ----------------------------------------------------------------------------- Profitability
with tabs["Profitability"]:
    if not avail["Profit"]:
        ui.empty_state("No profit column mapped", "Profitability analysis is skipped for this dataset.")
    else:
        profit, total = float(df["Profit"].sum()), float(df["Sales"].sum())
        ui.kpi_cards([{"label": "Total profit", "value": fmt_money(profit, cur)}, {"label": "Profit margin", "value": f"{profit / total * 100:.1f}%" if total else "n/a"}])
        for col in ("Category", "Region", "Product"):
            if avail[col]:
                pt = an.profit_by(df, col)
                ui.section(f"Profit by {col.lower()}")
                shown = pt.head(15) if col == "Product" else pt
                fig = px.bar(shown, x=col, y="Profit", color="Margin %", color_continuous_scale=["#EF4444", "#F59E0B", "#14B8A6"])
                fig.update_layout(xaxis_title=None)
                ui.plot(fig, key=f"pf_{col}", height=300)
        if avail["Product"]:
            hl = an.high_revenue_low_profit(df)
            ui.section("High revenue, low profit products", "Products in the top quarter by sales whose margin is below half the overall margin (or under 5%).")
            if hl is not None and len(hl):
                ui.table(ui.rnd(hl, 2))
            else:
                st.caption("No such products found (or too few products to judge).")

# ----------------------------------------------------------------------------- Distributions
with tabs["Distributions"]:
    num = [c for c in ("Sales", "Quantity", "Profit") if avail.get(c, c == "Sales")]
    ui.section("Distributions", "Histogram and box plot of each numeric field (transaction level).")
    cols = st.columns(len(num))
    for i, c in enumerate(num):
        with cols[i]:
            fig = px.histogram(df, x=c, nbins=40, marginal="box")
            fig.update_traces(marker_color=ui.PALETTE[i])
            fig.update_layout(xaxis_title=None, yaxis_title=None, title=c)
            ui.plot(fig, key=f"dist_{c}", height=340)
    corr = an.correlation_matrix(df)
    ui.section("Correlation", "Only Sales, Quantity and Profit are correlated - arbitrary columns are not, to avoid misleading results.")
    if corr is not None:
        fig = px.imshow(corr.round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale=["#EF4444", "#16223A", "#3B82F6"])
        ui.plot(fig, key="corr", height=320)
        st.caption("Correlation measures linear association at transaction level; it does not imply causation.")
    else:
        ui.empty_state("Correlation needs at least two numeric fields", "Map quantity or profit to see correlations.")
