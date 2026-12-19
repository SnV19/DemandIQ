import numpy as np
import pandas as pd
import pytest

from demandiq.preprocessing import aggregate_series, coerce_numeric, parse_dates, prepare
from demandiq.validation import assess_quality
from conftest import build, load_file


@pytest.mark.parametrize("raw,expected", [("$1,234.50", 1234.5), ("(120.00)", -120.0), ("1.234,56", 1234.56), (" 42 ", 42.0), ("-7", -7.0), ("12", 12.0)])
def test_coerce_numeric_formats(raw, expected):
    assert coerce_numeric(pd.Series([raw])).iloc[0] == pytest.approx(expected)


def test_coerce_numeric_bad_values_become_nan():
    out = coerce_numeric(pd.Series(["abc", None, "n/a", ""]))
    assert out.isna().all()


def test_dates_dayfirst_monthfirst_iso_and_ambiguous():
    d, note = parse_dates(pd.Series(["13/02/2020", "01/03/2020"]))
    assert d.iloc[0] == pd.Timestamp("2020-02-13") and d.iloc[1] == pd.Timestamp("2020-03-01") and "day-first" in note
    d, note = parse_dates(pd.Series(["02/13/2020", "03/01/2020"]))
    assert d.iloc[0] == pd.Timestamp("2020-02-13") and d.iloc[1] == pd.Timestamp("2020-03-01") and "month-first" in note
    d, _ = parse_dates(pd.Series(["2020-02-13", "2020-03-01"]))
    assert d.notna().all()
    d, note = parse_dates(pd.Series(["03/04/2020"]))
    assert "could not be determined" in note
    assert parse_dates(pd.Series(["03/04/2020"]), "day_first")[0].iloc[0] == pd.Timestamp("2020-04-03")
    assert parse_dates(pd.Series(["03/04/2020"]), "month_first")[0].iloc[0] == pd.Timestamp("2020-03-04")


def test_invalid_dates_become_nat():
    d, _ = parse_dates(pd.Series(["2020-01-01", "not a date", "31/31/2020", None]))
    assert d.notna().tolist() == [True, False, False, False]


def test_prepare_never_modifies_original_and_logs_every_removal():
    raw = load_file("invalid_values.csv")
    before = raw.copy(deep=True)
    ds = build("invalid_values.csv")
    pd.testing.assert_frame_equal(raw, before)  # original untouched
    p = ds.prepared
    assert p.n_raw == len(raw) and p.n_clean + len(p.removed) == p.n_raw  # nothing disappears silently
    reasons = p.removed["Reason"].value_counts().to_dict()
    assert reasons == {"Missing or invalid date": 3, "Missing or non-numeric sales value": 2, "Exact duplicate row": 3}
    assert (p.removed["SourceRow"] >= 1).all()
    assert any("Removed 3 row" in line for line in p.log)


def test_currency_strings_survive_cleaning():
    ds = build("invalid_values.csv")
    sales = ds.clean["Sales"]
    assert 1234.5 in set(sales.round(2)) and -120.0 in set(sales.round(2))


def test_missing_optional_text_becomes_unknown_and_rows_kept():
    ds = build("missing_values.csv")
    assert (ds.clean["Region"] == "Unknown").sum() > 0 and ds.clean["Region"].notna().all()
    assert ds.clean["Quantity"].isna().sum() > 0  # numeric optionals stay missing


def test_options_negative_and_duplicates():
    raw = pd.DataFrame({"d": ["2024-01-01", "2024-01-02", "2024-01-02"], "s": [10.0, -5.0, -5.0]})
    m = {"date": "d", "sales": "s"}
    assert len(prepare(raw, m, {}).clean) == 2  # duplicate removed, negative kept
    assert len(prepare(raw, m, {"drop_duplicates": False}).clean) == 3
    assert len(prepare(raw, m, {"negative_sales": "exclude", "drop_duplicates": False}).clean) == 1


def test_quality_report_counts(data_dir):
    raw = load_file("invalid_values.csv")
    from demandiq.schema import detect_mapping, suggestions_to_mapping

    q = assess_quality(raw, suggestions_to_mapping(detect_mapping(raw)))
    assert (q.n_invalid_dates, q.n_invalid_sales, q.n_duplicates, q.n_negative_sales) == (3, 2, 3, 1)
    assert "Exact duplicate rows" in q.problem_records and q.n_rows == len(raw)


def _tx(dates, vals=None):
    d = pd.to_datetime(dates)
    return pd.DataFrame({"Date": d, "Sales": vals if vals is not None else np.ones(len(d))})


def test_monthly_aggregation_matches_groupby(sample_ds):
    s, info = aggregate_series(sample_ds.clean, "M")
    manual = sample_ds.clean.groupby(sample_ds.clean["Date"].dt.to_period("M"))["Sales"].sum()
    assert len(s) == len(manual) == 48 and np.allclose(s.to_numpy(), manual.to_numpy())
    assert not info.dropped_first and not info.dropped_last


def test_incomplete_last_month_is_trimmed_but_can_be_kept():
    df = _tx(pd.date_range("2024-01-01", "2024-03-10", freq="D"))
    s, info = aggregate_series(df, "M")
    assert len(s) == 2 and info.dropped_last and any("incomplete" in n for n in info.notes)
    assert len(aggregate_series(df, "M", trim_partial=False)[0]) == 3


def test_missing_periods_zero_fill_and_interpolate_with_explanation():
    df = _tx(["2024-01-15", "2024-02-15", "2024-04-15"], [10.0, 20.0, 40.0])
    s, info = aggregate_series(df, "M", trim_partial=False)
    assert s.loc["2024-03-01"] == 0 and info.n_filled == 1 and any("zero" in n for n in info.notes)
    s2, info2 = aggregate_series(df, "M", fill="interpolate", trim_partial=False)
    assert s2.loc["2024-03-01"] == pytest.approx(30.0) and any("interpolation" in n for n in info2.notes)


def test_weekly_periods_start_on_monday():
    s, _ = aggregate_series(_tx(pd.date_range("2024-01-01", "2024-02-11", freq="D")), "W")
    assert (s.index.dayofweek == 0).all()


def test_empty_frame_is_safe():
    s, info = aggregate_series(pd.DataFrame({"Date": pd.to_datetime([]), "Sales": []}), "M")
    assert len(s) == 0 and info.notes
