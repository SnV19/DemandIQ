"""Business insights: observed facts, possible interpretations and suggested actions."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from demandiq import insights as ins_mod
from demandiq import results, ui
from demandiq.reporting import to_csv_bytes

ds = ui.require_dataset()
ctx = ui.sidebar_filters(ds)
df, cur = ctx.df, ds.currency
ui.page_header("Business Insights", "Plain-language findings calculated from your data - each separated into fact, interpretation and suggested action.")
ui.banner(ds, df, ctx.filters_text)

fc, an_res = results.current_forecast(ctx), results.current_anomalies(ctx)
with st.container(border=True):
    c1, c2 = st.columns([3, 1])
    c1.markdown("**Forecast and anomaly insights** are added when those analyses have been run for the current data selection. "
                + ("Both are available." if fc is not None and an_res is not None else "Run them on their pages, or use the button to run them with default settings (monthly, 6-period horizon, medium sensitivity)."))
    if (fc is None or an_res is None) and c2.button("Run default analyses", type="primary", width="stretch", key="ins_run"):
        with st.spinner("Running forecast and anomaly detection..."):
            errs = results.run_defaults(ctx)
        for k, v in errs.items():
            st.warning(f"{k}: {v}")
        st.rerun()

fc_tuple = (fc.ff, fc.bt, fc.y) if fc is not None else None
items = ins_mod.generate(df, ctx.freq, cur, fc_tuple, an_res)
if not items:
    ui.empty_state("No insights available for this selection", "Try widening the filters or mapping more columns (category, region, product, customer, profit).")
    st.stop()

topics = sorted({i.topic for i in items})
pick = ui.sticky(st.multiselect, "Topics", "ins_topics", default=topics, options=topics)
shown = [i for i in items if i.topic in pick]
st.caption(f"{len(shown)} insight(s). Interpretations are hypotheses to verify with business knowledge - not proven causes.")
for i in shown:
    st.markdown(
        f"<div class='diq-insight'><div class='topic'>{html.escape(i.topic)}</div><div class='title'>{html.escape(i.title)}</div>"
        f"<div class='row'><b>Observed fact</b><br>{html.escape(i.fact)}</div>"
        f"<div class='row'><b>Possible interpretation</b><br>{html.escape(i.interpretation)}</div>"
        f"<div class='row'><b>Suggested action</b><br>{html.escape(i.action)}</div></div>", unsafe_allow_html=True)

table = pd.DataFrame([{"Topic": i.topic, "Insight": i.title, "Observed fact": i.fact, "Possible interpretation": i.interpretation, "Suggested action": i.action} for i in shown])
st.download_button("Download insights (CSV)", to_csv_bytes(table), "demandiq_insights.csv", "text/csv", key="dl_ins")
