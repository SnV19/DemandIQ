"""Data explorer, data profile, removed records, exports and the PDF report."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from demandiq import insights as ins_mod
from demandiq import reporting, results, ui
from demandiq.utils import stable_hash

ds = ui.require_dataset()
ctx = ui.sidebar_filters(ds)
df, cur = ctx.df, ds.currency
ui.page_header("Data Explorer", "Inspect, search and export the original and processed data.")
ui.banner(ds, df, ctx.filters_text)

MAX_SHOW = 20_000
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
t_data, t_profile, t_removed, t_export = st.tabs(["Data", "Column profile", "Removed records", "Exports & report"])


def profile(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in frame.columns:
        s = frame[c]
        ex = s.dropna().iloc[0] if s.notna().any() else ""
        rows.append({"Column": c, "Type": str(s.dtype), "Non-null": int(s.notna().sum()), "Missing": int(s.isna().sum()), "Missing %": round(s.isna().mean() * 100, 2),
                     "Unique": int(s.nunique(dropna=True)), "Example": str(ex)[:40]})
    return pd.DataFrame(rows)


with t_data:
    view = ui.sticky(st.radio, "Dataset view", "ab_view", default="Processed (current filters)", options=["Processed (current filters)", "Processed (all rows)", "Original upload"], horizontal=True)
    frame = {"Processed (current filters)": df, "Processed (all rows)": ds.clean, "Original upload": ds.raw}[view]
    if view == "Original upload":
        st.caption("The original file exactly as read - never modified. Sidebar filters do not apply to this view.")
    c1, c2 = st.columns([2, 1])
    q = c1.text_input("Search", key="ex_search", placeholder="Type text to search across the selected column(s)...")
    colsel = c2.selectbox("Search in", ["All columns"] + list(frame.columns), key="ex_col")
    shown = frame
    if q:
        base = frame.iloc[:200_000]
        if colsel == "All columns":
            mask = np.zeros(len(base), dtype=bool)
            for c in base.columns:
                mask |= base[c].astype("string").str.contains(q, case=False, regex=False, na=False).to_numpy()
        else:
            mask = base[colsel].astype("string").str.contains(q, case=False, regex=False, na=False).to_numpy()
        shown = base[mask]
        if len(frame) > 200_000:
            st.caption("Search covers the first 200,000 rows.")
    ui.kpi_cards([{"label": "Rows shown", "value": f"{len(shown):,}", "sub": f"of {len(frame):,}"}, {"label": "Columns", "value": f"{frame.shape[1]}"}])
    cfg = {c: st.column_config.DateColumn(c, format="YYYY-MM-DD") for c in shown.columns
           if str(shown[c].dtype).startswith("datetime") and bool((shown[c].dropna() == shown[c].dropna().dt.normalize()).all())}
    st.dataframe(shown.head(MAX_SHOW), width="stretch", height=480, column_config=cfg)
    if len(shown) > MAX_SHOW:
        st.caption(f"Showing the first {MAX_SHOW:,} rows. Click column headers to sort; download the full data from the Exports tab.")

with t_profile:
    pview = st.radio("Profile of", ["Processed", "Original upload"], horizontal=True, key="ex_pview")
    pframe = ds.clean if pview == "Processed" else ds.raw
    ui.table(profile(pframe), height=380)
    ui.section("Descriptive statistics")
    num = pframe.select_dtypes("number")
    if not num.empty:
        st.dataframe(num.describe().T.round(2), width="stretch")
    cat = pframe.select_dtypes(exclude="number").drop(columns=[c for c in pframe.columns if str(pframe[c].dtype).startswith("datetime")], errors="ignore")
    if not cat.empty:
        st.dataframe(cat.describe().T.astype(str), width="stretch")

with t_removed:
    rem = ds.removed
    if rem.empty:
        st.success("No rows were removed during cleaning.", icon=":material/check_circle:")
    else:
        ui.section("Why rows were removed")
        ui.table(rem["Reason"].value_counts().rename_axis("Reason").reset_index(name="Rows"))
        for line in ds.prepared.log:
            st.caption(line)
        ui.table(rem.head(MAX_SHOW), height=380)
        st.download_button("Download removed records (CSV)", reporting.to_csv_bytes(rem), "demandiq_removed_records.csv", "text/csv", key="dl_removed")

with t_export:
    ui.section("Datasets")
    big = len(ds.clean) > 100_000
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Cleaned dataset** (all rows, standard column names)")
        st.download_button("CSV", reporting.to_csv_bytes(ds.clean), "demandiq_cleaned.csv", "text/csv", key="dl_clean_csv")
        if not big:
            st.download_button("Excel", reporting.to_excel_bytes({"Cleaned data": ds.clean}), "demandiq_cleaned.xlsx", XLSX, key="dl_clean_xlsx")
        else:
            st.caption("Excel export is offered for datasets up to 100,000 rows.")
    with b:
        st.markdown(f"**Filtered dataset** ({len(df):,} rows)")
        st.download_button("CSV", reporting.to_csv_bytes(df), "demandiq_filtered.csv", "text/csv", key="dl_filt_csv")
        if len(df) <= 100_000:
            st.download_button("Excel", reporting.to_excel_bytes({"Filtered data": df}), "demandiq_filtered.xlsx", XLSX, key="dl_filt_xlsx")

    fc, an_res, segs = results.current_forecast(ctx), results.current_anomalies(ctx), results.current_segments(ctx)
    ui.section("Analysis results", "Available after the analysis has been run for the current filters (run it on its page, or generate the report below).")
    sheets: dict[str, pd.DataFrame] = {}
    if fc is not None:
        sheets["Forecast"] = fc.ff.table
        sheets["Model comparison"] = fc.bt.metrics
    if an_res is not None:
        sheets["Anomalies"] = an_res.anomalies.drop(columns=[c for c in an_res.anomalies.columns if c.startswith("flag_")])
    for ent, seg in segs.items():
        sheets[f"{ent} segments"] = seg.assignments.reset_index()
    ins_items = ins_mod.generate(df, ctx.freq, cur, (fc.ff, fc.bt, fc.y) if fc else None, an_res)
    ins_table = pd.DataFrame([{"Topic": i.topic, "Insight": i.title, "Observed fact": i.fact, "Possible interpretation": i.interpretation, "Suggested action": i.action} for i in ins_items])
    sheets["Business insights"] = ins_table
    cols = st.columns(3)
    for i, (name, tbl) in enumerate(sheets.items()):
        with cols[i % 3]:
            st.markdown(f"**{name}**")
            st.download_button("CSV", reporting.to_csv_bytes(tbl), f"demandiq_{name.lower().replace(' ', '_')}.csv", "text/csv", key=f"dl_x_{i}_csv")
    if len(sheets) > 1:
        st.download_button("All results in one Excel workbook", reporting.to_excel_bytes(sheets), "demandiq_results.xlsx", XLSX, key="dl_all_xlsx", type="primary")
    missing = [n for n, ok in (("forecast", fc), ("anomalies", an_res)) if ok is None]
    if missing:
        st.caption(f"Not yet run for these filters: {', '.join(missing)}.")

    ui.section("PDF analysis report", "A professional summary of the CURRENT dataset: quality, KPIs, analytics, forecast, anomalies, segments, insights, limitations.")
    st.caption("Any analysis that has not been run yet is run with default settings (monthly frequency, 6-period forecast, medium anomaly sensitivity).")
    rsig = stable_hash({"f": ctx.filter_sig, "freq": ctx.freq})
    if st.button("Generate PDF report", type="primary", key="rep_gen"):
        with st.spinner("Running analyses and building the report..."):
            errs = results.run_defaults(ctx)
            fc, an_res, segs = results.current_forecast(ctx), results.current_anomalies(ctx), results.current_segments(ctx)
            ins_items = ins_mod.generate(df, ctx.freq, cur, (fc.ff, fc.bt, fc.y) if fc else None, an_res)
            pdf = reporting.build_pdf_report(ds, df, ctx.freq, ctx.filters_text, fc, an_res, segs, ins_items, errs.get("forecast"), errs.get("anomaly"))
        st.session_state["res_report"] = {"sig": rsig, "pdf": pdf}
    rep = st.session_state.get("res_report")
    if rep and rep["sig"] == rsig:
        st.success("Report ready.", icon=":material/check_circle:")
        st.download_button("Download report (PDF)", rep["pdf"], "demandiq_report.pdf", "application/pdf", key="dl_pdf")
