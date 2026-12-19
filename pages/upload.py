"""Upload, column mapping, validation and confirmation."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from demandiq import state, ui
from demandiq.ingest import IngestError, excel_sheets, read_table
from demandiq.pipeline import build_dataset
from demandiq.schema import FIELD_ORDER, FIELD_SPECS, detect_mapping, suggestions_to_mapping, validate_mapping
from demandiq.utils import MAX_FILE_MB, MAX_ROWS, file_hash
from demandiq.validation import assess_quality

NONE = "- not used -"
DATE_FORMATS = {"Auto-detect": "auto", "Day first (DD/MM/YYYY)": "day_first", "Month first (MM/DD/YYYY)": "month_first"}


@st.cache_data(show_spinner="Checking data quality...", max_entries=8)
def _quality(tag: str, mapping_json: str, date_format: str, _raw: pd.DataFrame):
    return assess_quality(_raw, json.loads(mapping_json), date_format)


ui.page_header("Data Upload & Configuration", "Bring your own sales data: upload, confirm the detected columns, review data quality, then analyse.")

active = state.get_dataset()
if active is not None:
    kind = "sample" if active.source == "sample" else "uploaded"
    st.info(f"Currently active: **{active.name}** ({kind}, {active.prepared.n_clean:,} rows). Uploading a new file replaces the uploaded dataset and clears results based on the previous data.", icon=":material/info:")

with st.expander("Which datasets work?", expanded=active is None):
    st.markdown(
        f"""
**Formats:** CSV (comma, semicolon, tab or pipe separated) and Excel `.xlsx` - up to {MAX_FILE_MB} MB / {MAX_ROWS:,} rows.

**Required columns:** a **date** (order/transaction/invoice date) and a **sales / revenue** amount.
**Optional columns:** quantity, product, category, region/location, customer, order/transaction ID and profit. Missing optional columns simply switch off the analyses that need them.

Column names do not need to match exactly (`Revenue`, `Units Sold`, `Territory`, `Transaction Date`... are recognised) and you can correct the mapping manually.
Each row should be one transaction or order line - the data is aggregated for you.
        """)

n_up = st.session_state.get("uploader_n", 0)  # bumping this key empties the uploader widget
up = st.file_uploader("Upload a CSV or Excel (.xlsx) file", type=["csv", "xlsx"], key=f"uploader_{n_up}", help="The file is processed in memory only and never stored on disk.")

if up is not None:
    data = up.getvalue()
    digest = file_hash(data)
    ext = up.name.lower().rsplit(".", 1)[-1]
    sheet = None
    try:
        if ext == "xlsx":
            sheets = excel_sheets(data)
            if len(sheets) > 1:
                sheet = st.selectbox("Worksheet", sheets, key="upl_sheet_sel")
            else:
                sheet = sheets[0]
        stage_key = f"{digest}|{sheet}"
        if st.session_state.get("upl_stage_key") != stage_key:
            with st.spinner("Reading file..."):
                raw = read_table(data, up.name, sheet)
            state.clear_staging()  # new file: drop the previous staged data and mapping widgets
            for k in [k for k in st.session_state if isinstance(k, str) and k.startswith(("w_map_", "s_map_"))]:
                del st.session_state[k]
            st.session_state.update({"upl_raw": raw, "upl_name": up.name, "upl_digest": digest, "upl_sheet": sheet, "upl_stage_key": stage_key})
    except IngestError as exc:
        st.error(str(exc), icon=":material/error:")
        st.stop()

if st.session_state.get("upl_raw") is None:
    ui.empty_state("No file staged yet", "Upload a CSV or Excel file above, or use the sample dataset from the sidebar.")
    st.stop()

raw: pd.DataFrame = st.session_state["upl_raw"]
name: str = st.session_state["upl_name"]
tag = st.session_state["upl_stage_key"]
digest = st.session_state["upl_digest"]

top = st.columns([4, 1])
top[0].success(f"**{name}** - {len(raw):,} rows x {raw.shape[1]} columns", icon=":material/check_circle:")
if top[1].button("Remove file", width="stretch", key="upl_remove"):
    state.clear_staging()
    st.session_state["uploader_n"] = n_up + 1
    st.rerun()

with st.expander("Preview (first 10 rows of your file)", expanded=False):
    ui.table(raw.head(10))

# ----------------------------------------------------------------------------- 1. column mapping
ui.section("1. Confirm the columns", "DemandIQ guessed the columns from their names and contents. Check the guesses and correct anything that is wrong.")
sugg = detect_mapping(raw)
cols = list(raw.columns)
mapping: dict[str, str | None] = {}
grid = st.columns(3)
for i, field in enumerate(FIELD_ORDER):
    spec, sg = FIELD_SPECS[field], sugg[field]
    with grid[i % 3]:
        label = spec["label"] + (" *" if spec["required"] else " (optional)")
        choice = ui.sticky(st.selectbox, label, f"map_{tag}_{field}", default=sg.column or NONE, options=[NONE] + cols)
        mapping[field] = None if choice == NONE else choice
        if choice == (sg.column or NONE):
            st.caption(f"Auto-detected ({sg.confidence} confidence)" if sg.column else "Not detected")
        else:
            st.caption("Set by you")
problems = validate_mapping(mapping, raw)
for p in problems:
    st.error(p, icon=":material/error:")
low = [FIELD_SPECS[f]["label"] for f, s in sugg.items() if s.column and s.confidence == "Low" and mapping[f] == s.column]
if low:
    st.warning(f"Low-confidence detection for: {', '.join(low)}. Please double-check.", icon=":material/warning:")

# ----------------------------------------------------------------------------- 2. settings
with st.expander("Cleaning and display settings", expanded=False):
    s1, s2 = st.columns(2)
    with s1:
        fmt_label = ui.sticky(st.selectbox, "Date format", f"map_{tag}_datefmt", default="Auto-detect", options=list(DATE_FORMATS),
                              help="Choose explicitly if day/month order is ambiguous in your file.")
        currency = ui.sticky(st.text_input, "Currency symbol (display only)", f"map_{tag}_cur", default="", max_chars=4, placeholder="e.g. $ or EUR")
    with s2:
        drop_dup = ui.sticky(st.checkbox, "Remove exact duplicate rows", f"map_{tag}_dups", default=True,
                             help="Rows identical in every column. Removed rows are listed in the Data Explorer.")
        neg = ui.sticky(st.radio, "Negative sales values", f"map_{tag}_neg", default="Keep (returns/refunds)", options=["Keep (returns/refunds)", "Exclude"], horizontal=True)
options = {"date_format": DATE_FORMATS[fmt_label], "drop_duplicates": bool(drop_dup), "negative_sales": "keep" if neg.startswith("Keep") else "exclude", "currency": currency or ""}

# ----------------------------------------------------------------------------- 3. data quality
ui.section("2. Data quality report", "What DemandIQ found with the columns selected above. Nothing is removed silently.")
if problems:
    ui.empty_state("Fix the column selection to see the quality report")
    st.stop()
q = _quality(tag, json.dumps(mapping, sort_keys=True), options["date_format"], raw)
ui.kpi_cards([
    {"label": "Rows", "value": f"{q.n_rows:,}", "sub": f"{q.n_cols} columns"},
    {"label": "Date range", "value": f"{q.date_min:%Y-%m-%d}" if q.date_min is not None else "n/a", "sub": f"to {q.date_max:%Y-%m-%d}" if q.date_max is not None else ""},
    {"label": "Usable rows", "value": f"{q.score}%", "sub": "valid date, sales, not duplicate", "help": "Share of rows without an invalid date, invalid sales value or exact duplicate"},
    {"label": "Duplicates", "value": f"{q.n_duplicates:,}"},
    {"label": "Invalid dates", "value": f"{q.n_invalid_dates:,}"},
    {"label": "Invalid sales", "value": f"{q.n_invalid_sales:,}"},
])
st.caption(q.date_note)
for issue in q.issues:
    {"error": st.error, "warning": st.warning, "info": st.info, "success": st.success}[issue["severity"]](issue["message"])
m1, m2 = st.columns(2)
with m1:
    ui.section("Missing values by column")
    ui.table(q.missing[q.missing["Missing"] > 0].sort_values("Missing", ascending=False) if (q.missing["Missing"] > 0).any() else pd.DataFrame({"Result": ["No missing values"]}), height=240)
with m2:
    ui.section("Inspect problematic records")
    if q.problem_records:
        which = st.selectbox("Problem type", list(q.problem_records), key="upl_prob")
        st.caption(f"Showing up to {len(q.problem_records[which]):,} rows (original data).")
        ui.table(q.problem_records[which], height=240)
    else:
        st.caption("No problematic records to show.")
ui.note("Rows with a missing/invalid date or sales value cannot be analysed and are excluded after you confirm. Missing text fields (product, region...) are labelled 'Unknown'. Negative and zero sales are kept unless you choose otherwise.")

# ----------------------------------------------------------------------------- 4. confirm
ui.section("3. Confirm and analyse")
if st.button("Confirm and analyse", type="primary", key="upl_confirm"):
    try:
        with st.spinner("Processing your dataset..."):
            ds = build_dataset(raw, name, "upload", mapping, options, digest)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    state.activate("upload", ds)
    state.clear_staging()
    st.session_state["uploader_n"] = n_up + 1
    st.switch_page("pages/overview.py")
