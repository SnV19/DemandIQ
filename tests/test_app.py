"""End-to-end tests that drive the real Streamlit app (headless) with Streamlit's AppTest."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).parent / "test_datasets"
APP = str(ROOT / "app.py")
PAGES = ["analytics", "forecasting", "anomalies", "segmentation", "insights", "explorer", "upload", "overview"]


def fresh() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    return at


def go(at, page):
    return at.switch_page(f"pages/{page}.py").run()


def use_sample(at):
    at.button(key="land_sample").click().run()
    return at


def upload(at, name=None, data=None, filename=None):
    go(at, "upload")
    payload = data if data is not None else (DATA / name).read_bytes()
    at.file_uploader[0].set_value((filename or name, payload, "application/octet-stream"))
    return at.run()


def confirm(at):
    return at.button(key="upl_confirm").click().run()


def load_via_ui(at, name):
    upload(at, name)
    assert not at.exception, [e.value for e in at.exception]
    return confirm(at)


def no_errors(at, where=""):
    assert not at.exception, f"{where}: {[e.value for e in at.exception]}"


def html(at):
    return " ".join(m.value for m in at.markdown)


def kpi(at, label):
    import re
    m = re.search(rf"<div class='l'>{re.escape(label)}</div><div class='v'>([^<]*)</div>", html(at))
    return m.group(1) if m else None


# ----------------------------------------------------------------------------- landing + sample
def test_landing_page_loads_with_both_entry_options():
    at = fresh()
    no_errors(at)
    assert {"Explore sample data", "Upload a file"} <= {b.label for b in at.button}
    assert "Turn Sales Data Into Smarter Decisions." in html(at)
    assert at.session_state["active_source"] if "active_source" in at.session_state else True


def test_every_page_without_a_dataset_shows_a_helpful_empty_state_not_a_crash():
    at = fresh()
    for page in PAGES[:-2] + ["explorer"]:
        go(at, page)
        no_errors(at, page)
        assert "No dataset selected" in html(at) or page == "upload"


def test_sample_dataset_loads_through_the_same_pipeline_and_all_pages_work():
    at = use_sample(fresh())
    no_errors(at, "overview")
    assert at.session_state["active_source"] == "sample" and kpi(at, "Total Sales") == "$2.3M" and kpi(at, "Orders") == "4,922"
    assert "Sample dataset" in html(at)
    for page in PAGES:
        go(at, page)
        no_errors(at, page)


def test_forecast_page_runs_from_the_ui_and_stores_a_leak_free_result():
    at = use_sample(fresh())
    go(at, "forecasting")
    assert "Ready when you are" in html(at)           # nothing is shown until the user runs it
    at.button(key="fc_run").click().run()
    no_errors(at)
    b = at.session_state["res_forecast"]["bundle"]
    assert b.ff.table["Date"].min() > b.y.index.max() and b.bt.recommended in b.bt.models_run
    assert any("Recommended" in s.value for s in at.success)
    assert kpi(at, "Backtest reliability") in ("Reasonable", "Moderate", "Low")


def test_changing_the_forecast_settings_hides_the_previous_result_until_rerun():
    at = use_sample(fresh())
    go(at, "forecasting")
    at.button(key="fc_run").click().run()
    assert at.session_state["res_forecast"]
    at.number_input(key="w_fc_h_M").set_value(9).run()
    assert any("Press **Run forecast**" in i.value for i in at.info)
    assert "Backtest reliability" not in html(at)


def test_sidebar_filters_drive_every_calculation(sample_total=None):
    at = use_sample(fresh())
    total_all = kpi(at, "Total Sales")
    [m for m in at.sidebar.multiselect if m.label == "Category"][0].select("Technology").run()
    assert kpi(at, "Total Sales") not in (None, total_all) and "$827.5K" == kpi(at, "Total Sales")
    assert "of 9,800 rows" in html(at) and "Category: Technology" in html(at)
    go(at, "analytics")                                 # the filter persists across pages
    no_errors(at)
    assert "Category: Technology" in html(at)
    go(at, "explorer")
    no_errors(at)
    assert "Category: Technology" in html(at)


# ----------------------------------------------------------------------------- upload flows
def test_upload_with_different_column_names_maps_automatically():
    at = fresh()
    upload(at, "renamed_columns.csv")
    no_errors(at)
    sel = {s.label: s.value for s in at.selectbox if s.label.endswith(("*", "(optional)"))}
    assert sel["Date *"] == "Transaction Date" and sel["Sales / Revenue *"] == "Revenue" and sel["Quantity (optional)"] == "Units Sold"
    assert sel["Region / Location (optional)"] == "Territory" and sel["Customer (optional)"] == "Client ID" and sel["Product (optional)"] == "Product Name"
    confirm(at)
    no_errors(at)
    assert at.session_state["active_source"] == "upload" and at.session_state["ds_upload"].name == "renamed_columns.csv"
    assert kpi(at, "Units Sold") is not None and kpi(at, "Total Profit") is None   # quantity KPI appears; profit KPI does not
    assert "Uploaded dataset" in html(at) and "Superstore" not in html(at)


def test_excel_upload_works():
    at = fresh()
    upload(at, "renamed_columns.xlsx")
    no_errors(at)
    confirm(at)
    no_errors(at)
    assert at.session_state["ds_upload"].prepared.n_clean == 2579


def test_manual_mapping_when_names_are_unrecognisable():
    csv = b"when,howmuch,thing\n2024-01-05,10,a\n2024-01-20,12,b\n2024-02-11,9,c\n"
    at = fresh()
    upload(at, data=csv, filename="odd.csv")
    assert any("required" in e.value for e in at.error)                   # Date + Sales required, not detected
    assert not [b for b in at.button if b.key == "upl_confirm"]           # cannot confirm an invalid mapping
    [s for s in at.selectbox if s.label == "Date *"][0].select("when").run()
    [s for s in at.selectbox if s.label == "Sales / Revenue *"][0].select("howmuch").run()
    assert not at.error and [b for b in at.button if b.key == "upl_confirm"]
    confirm(at)
    no_errors(at)
    ds = at.session_state["ds_upload"]
    assert ds.mapping["date"] == "when" and ds.clean["Sales"].sum() == 31


def test_same_column_cannot_be_used_for_two_fields():
    at = fresh()
    upload(at, "minimal_date_amount.csv")
    [s for s in at.selectbox if s.label == "Product (optional)"][0].select("Amount").run()
    assert any("more than one field" in e.value for e in at.error)


def test_invalid_values_are_reported_never_silently_dropped():
    at = fresh()
    upload(at, "invalid_values.csv")
    no_errors(at)
    msgs = " ".join(w.value for w in at.warning) + " ".join(i.value for i in at.info)
    assert "duplicate" in msgs and "unreadable date" in msgs and "non-numeric sales" in msgs
    confirm(at)
    ds = at.session_state["ds_upload"]
    assert ds.prepared.n_raw == 403 and ds.prepared.n_clean == 395 and len(ds.removed) == 8
    go(at, "explorer")
    no_errors(at)


@pytest.mark.parametrize("name", ["malformed_binary.csv", "empty.csv", "header_only.csv", "corrupt.xlsx"])
def test_malformed_uploads_show_a_friendly_error_and_do_not_crash(name):
    at = fresh()
    upload(at, name)
    no_errors(at)
    assert at.error and "upl_raw" not in at.session_state


def test_dataset_with_missing_optional_columns_never_crashes_any_page():
    at = fresh()
    load_via_ui(at, "minimal_date_amount.csv")
    no_errors(at, "after confirm")
    assert kpi(at, "Transactions") is not None and kpi(at, "Customers") is None
    for page in ("overview", "analytics", "anomalies", "segmentation", "insights", "explorer"):
        go(at, page)
        no_errors(at, page)
    go(at, "forecasting")
    at.button(key="fc_run").click().run()
    no_errors(at, "forecast")
    assert [t for t in at.get("tab")]


def test_daily_profit_dataset_works_end_to_end():
    at = fresh()
    load_via_ui(at, "daily_store_profit.csv")
    no_errors(at)
    assert kpi(at, "Total Profit") is not None and kpi(at, "Profit Margin") is not None
    for page in ("analytics", "anomalies", "segmentation", "insights"):
        go(at, page)
        no_errors(at, page)


def test_missing_values_dataset_is_cleaned_and_explained():
    at = fresh()
    load_via_ui(at, "missing_values.csv")
    no_errors(at)
    ds = at.session_state["ds_upload"]
    assert ds.prepared.n_clean < ds.prepared.n_raw and len(ds.removed) == ds.prepared.n_raw - ds.prepared.n_clean
    assert (ds.clean["Region"] == "Unknown").any()


# ----------------------------------------------------------------------------- switching / isolation
def test_uploading_a_different_dataset_leaves_no_stale_results():
    at = use_sample(fresh())
    sample_total = kpi(at, "Total Sales")
    go(at, "forecasting")
    at.button(key="fc_run").click().run()
    sample_sum = float(at.session_state["res_forecast"]["bundle"].y.sum())
    go(at, "anomalies")
    assert "res_anomaly" in at.session_state
    [m for m in at.sidebar.multiselect if m.label == "Category"][0].select("Technology").run()
    assert any("f_Category" in k for k in at.session_state.keys())          # the old data's filter selection exists ...

    load_via_ui(at, "renamed_columns.csv")                                  # ... then switch to a different dataset
    no_errors(at)
    for key in ("res_forecast", "res_anomaly", "res_seg_Product", "res_report"):
        assert key not in at.session_state, f"stale {key} survived a dataset change"
    assert at.session_state["s_f_Category"] == []                           # ... and the old selection ("Technology") did not carry over
    assert kpi(at, "Total Sales") != sample_total

    go(at, "forecasting")
    assert "Ready when you are" in html(at)
    at.button(key="fc_run").click().run()
    new_sum = float(at.session_state["res_forecast"]["bundle"].y.sum())
    assert new_sum != sample_sum and new_sum < sample_sum / 5                # results come from the new data (about 0.15M vs 2.3M)
    assert at.session_state["ds_sample"].name.startswith("Superstore")       # the sample slot stays isolated from the upload


def test_uploading_a_second_file_replaces_the_first():
    at = fresh()
    load_via_ui(at, "renamed_columns.csv")
    first = at.session_state["ds_upload"].uid
    load_via_ui(at, "injected_anomalies.csv")
    no_errors(at)
    assert at.session_state["ds_upload"].uid != first and at.session_state["ds_upload"].name == "injected_anomalies.csv"
    assert "res_forecast" not in at.session_state


# ----------------------------------------------------------------------------- analyses use the active data
def test_anomaly_page_finds_the_injected_anomalies_in_the_uploaded_data():
    at = fresh()
    load_via_ui(at, "injected_anomalies.csv")
    go(at, "anomalies")
    no_errors(at)
    found = {str(d.date()) for d in at.session_state["res_anomaly"]["res"].anomalies["Date"]}
    assert {"2019-11-01", "2021-02-01", "2022-05-01"} <= found
    assert int(kpi(at, "Anomalies found")) >= 3


def test_segmentation_page_labels_match_data_on_uploaded_dataset():
    at = fresh()
    load_via_ui(at, "renamed_columns.csv")
    go(at, "segmentation")
    no_errors(at)
    seg = at.session_state["res_seg_Product"]["res"]
    assert seg is not None and set(seg.profile["Segment"]) == set(seg.assignments["Segment"])
    [s for s in at.selectbox if s.label == "Segment by"][0].select("Customer").run()
    no_errors(at)
    assert at.session_state["res_seg_Customer"]["res"].rfm


def test_report_and_exports_via_the_ui():
    at = fresh()
    load_via_ui(at, "renamed_columns.csv")
    go(at, "explorer")
    at.button(key="rep_gen").click().run()
    no_errors(at)
    pdf = at.session_state["res_report"]["pdf"]
    assert pdf[:5] == b"%PDF-" and len(pdf) > 20_000
    go(at, "insights")
    no_errors(at)
    assert at.session_state["res_forecast"] and at.session_state["res_anomaly"]    # report generation ran the missing analyses
