import io

import pandas as pd
import pytest
from pypdf import PdfReader

from demandiq import analytics as an
from demandiq import insights as ins
from demandiq import reporting
from demandiq.pipeline import ForecastBundle, build_dataset, default_forecast_cfg, safe_anomalies, safe_forecast, safe_segment
from demandiq.preprocessing import aggregate_series
from conftest import build, load_file

FILES = ["renamed_columns.csv", "renamed_columns.xlsx", "minimal_date_amount.csv", "daily_store_profit.csv", "missing_values.csv", "invalid_values.csv", "short_history.csv", "injected_anomalies.csv"]


@pytest.mark.parametrize("name", FILES)
def test_every_test_dataset_builds_and_keeps_original_intact(name):
    raw = load_file(name)
    snapshot = raw.copy(deep=True)
    ds = build(name)
    pd.testing.assert_frame_equal(raw, snapshot)
    assert ds.prepared.n_raw == len(raw) and ds.prepared.n_clean + len(ds.removed) == len(raw)
    assert {"Date", "Sales"} <= set(ds.clean.columns) and ds.clean["Date"].is_monotonic_increasing


def test_dataset_ids_are_unique_per_content_and_mapping_but_stable_otherwise(sample_ds):
    from demandiq.pipeline import load_sample

    assert load_sample().uid == sample_ds.uid
    assert build("renamed_columns.csv").uid != build("missing_values.csv").uid
    raw = load_file("renamed_columns.csv")
    m = dict(build("renamed_columns.csv").mapping)
    m2 = {**m, "quantity": None}
    assert build_dataset(raw, "x", "upload", m, {}, "d").uid != build_dataset(raw, "x", "upload", m2, {}, "d").uid


def test_kpis_only_show_what_the_dataset_supports(sample_ds):
    labels = {k["label"] for k in an.kpis(sample_ds.clean)}
    assert {"Total Sales", "Orders", "Avg Order Value", "Products", "Customers"} <= labels and not ({"Units Sold", "Total Profit", "Profit Margin"} & labels)
    minimal = {k["label"] for k in an.kpis(build("minimal_date_amount.csv").clean)}
    assert minimal == {"Total Sales", "Transactions", "Avg Transaction"}
    full = {k["label"] for k in an.kpis(build("daily_store_profit.csv").clean)}
    assert {"Units Sold", "Total Profit", "Profit Margin", "Products"} <= full and "Customers" not in full


def test_kpi_values_are_computed_not_hardcoded(sample_ds):
    k = {x["label"]: x for x in an.kpis(sample_ds.clean)}
    assert "2.3M" in k["Total Sales"]["value"] and k["Orders"]["value"] == f"{sample_ds.clean['OrderID'].nunique():,}"
    half = an.kpis(sample_ds.clean[sample_ds.clean["Region"] == "West"])
    assert {x["label"]: x for x in half}["Total Sales"]["value"] != k["Total Sales"]["value"]


def test_excel_and_csv_exports_are_valid(sample_ds):
    tbl = sample_ds.clean.head(50)
    assert pd.read_csv(io.BytesIO(reporting.to_csv_bytes(tbl))).shape[0] == 50
    xlsx = reporting.to_excel_bytes({"Cleaned data": tbl, "Second/sheet:with*bad?chars": tbl.head(3), "Cleaned data ": tbl.head(2)})
    sheets = pd.read_excel(io.BytesIO(xlsx), sheet_name=None)
    assert len(sheets) == 3 and all(len(n) <= 31 for n in sheets) and len(sheets["Cleaned data"]) == 50


@pytest.fixture(scope="module")
def full_analysis(renamed_ds):
    df = renamed_ds.clean
    fb, err = safe_forecast(df, **default_forecast_cfg(["Naive", "Seasonal Naive", "SARIMA", "XGBoost"]))
    assert err is None and isinstance(fb, ForecastBundle)
    anom, _ = safe_anomalies(fb.y, "M", "Medium", ["residual_z", "iforest"])
    segs = {e: safe_segment(df, e)[0] for e in ("Product", "Customer")}
    items = ins.generate(df, "M", "", (fb.ff, fb.bt, fb.y), anom)
    return fb, anom, segs, items


def test_pdf_report_is_valid_and_uses_only_the_current_dataset(renamed_ds, full_analysis):
    fb, anom, segs, items = full_analysis
    pdf = reporting.build_pdf_report(renamed_ds, renamed_ds.clean, "M", "", fb, anom, segs, items)
    assert pdf[:5] == b"%PDF-" and len(pdf) > 20_000
    reader = PdfReader(io.BytesIO(pdf))
    text = "\n".join(p.extract_text() for p in reader.pages)
    assert len(reader.pages) >= 5
    for section in ("Dataset overview", "Data quality summary", "Key performance indicators", "Sales analytics", "Forecasting methodology", "Model comparison",
                    "Anomaly detection summary", "Segmentation findings", "Business insights", "Limitations and assumptions"):
        assert section in text, section
    assert "renamed_columns.csv" in text and "Superstore" not in text and "Technology" not in text   # nothing from another dataset leaks in


def test_pdf_report_degrades_gracefully_when_analyses_are_unavailable(renamed_ds):
    pdf = reporting.build_pdf_report(renamed_ds, renamed_ds.clean, "M", "Region: North", None, None, {}, [], "Not enough history.", "Too few periods.")
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "Not enough history." in text and "Too few periods." in text and "Region: North" in text


def test_pdf_handles_currency_symbols_outside_latin1(renamed_ds):
    renamed_ds.options["currency"] = "\u20b9"
    try:
        assert reporting.build_pdf_report(renamed_ds, renamed_ds.clean, "M", "", None, None, {}, [])[:5] == b"%PDF-"
    finally:
        renamed_ds.options["currency"] = ""


def test_insights_are_data_driven_and_separate_fact_interpretation_action(sample_ds, renamed_ds):
    a = ins.generate(sample_ds.clean, "M", "$")
    b = ins.generate(renamed_ds.clean, "M", "")
    assert a and b and {i.title for i in a} != {i.title for i in b}
    for i in a + b:
        assert i.fact and i.interpretation and i.action and any(ch.isdigit() for ch in i.fact)
    cat = [i for i in a if i.topic == "Category"][0]
    assert "Technology" in cat.fact and "36.6%" in cat.fact           # computed from the data
    assert not any(i.topic in ("Forecast", "Anomalies") for i in a)   # not claimed unless analyses were actually run


def test_insights_skip_sections_the_dataset_cannot_support():
    topics = {i.topic for i in ins.generate(build("minimal_date_amount.csv").clean, "M", "")}
    assert not topics & {"Category", "Region", "Products", "Customers", "Profit"}
