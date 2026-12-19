"""Data-quality assessment for an uploaded dataset and a proposed column mapping."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .preprocessing import coerce_numeric, parse_dates
from .schema import FIELD_SPECS


@dataclass
class QualityReport:
    n_rows: int
    n_cols: int
    date_min: pd.Timestamp | None
    date_max: pd.Timestamp | None
    missing: pd.DataFrame                      # per original column
    n_duplicates: int
    n_invalid_dates: int
    n_invalid_sales: int
    n_negative_sales: int
    n_zero_sales: int
    non_numeric: dict[str, int] = field(default_factory=dict)   # optional numeric fields
    issues: list[dict] = field(default_factory=list)            # {severity, message}
    problem_records: dict[str, pd.DataFrame] = field(default_factory=dict)
    date_note: str = ""

    @property
    def score(self) -> int:
        """A simple 0-100 indicator (not a formal metric): penalises the share of unusable rows."""
        if not self.n_rows:
            return 0
        bad = self.n_invalid_dates + self.n_invalid_sales + self.n_duplicates
        return int(round(100 * max(0.0, 1 - bad / self.n_rows)))


def assess_quality(raw: pd.DataFrame, mapping: dict[str, str | None], date_format: str = "auto", max_problem_rows: int = 2000) -> QualityReport:
    n = len(raw)
    miss = raw.isna().sum()
    missing = pd.DataFrame({"Column": miss.index, "Missing": miss.values, "Missing %": np.round(miss.values / max(n, 1) * 100, 2)})
    dates, date_note = parse_dates(raw[mapping["date"]], date_format)
    sales = coerce_numeric(raw[mapping["sales"]])
    inv_date = dates.isna()
    inv_sales = sales.isna()
    dup = raw.duplicated(keep="first")
    neg, zero = sales < 0, sales == 0

    non_numeric: dict[str, int] = {}
    for key in ("quantity", "profit"):
        col = mapping.get(key)
        if col:
            vals = coerce_numeric(raw[col])
            non_numeric[FIELD_SPECS[key]["label"]] = int((vals.isna() & raw[col].notna()).sum())

    problems: dict[str, pd.DataFrame] = {}

    def keep(name: str, mask: pd.Series) -> None:
        if int(mask.sum()):
            problems[name] = raw.loc[mask].head(max_problem_rows)

    keep("Invalid or missing dates", inv_date)
    keep("Missing or non-numeric sales", inv_sales)
    keep("Negative sales", neg)
    keep("Zero sales", zero)
    keep("Exact duplicate rows", dup)

    issues: list[dict] = []

    def add(sev: str, msg: str) -> None:
        issues.append({"severity": sev, "message": msg})

    pct = lambda c: f"{c / max(n, 1) * 100:.1f}%"  # noqa: E731
    if inv_date.sum():
        add("error" if inv_date.mean() > 0.2 else "warning", f"{int(inv_date.sum()):,} row(s) ({pct(inv_date.sum())}) have a missing or unreadable date and will be excluded.")
    if inv_sales.sum():
        add("error" if inv_sales.mean() > 0.2 else "warning", f"{int(inv_sales.sum()):,} row(s) ({pct(inv_sales.sum())}) have a missing or non-numeric sales value and will be excluded.")
    if dup.sum():
        add("warning", f"{int(dup.sum()):,} exact duplicate row(s) found. They are removed by default - this can be changed in the settings.")
    if neg.sum():
        add("info", f"{int(neg.sum()):,} row(s) have negative sales (possibly returns or refunds).")
    if zero.sum():
        add("info", f"{int(zero.sum()):,} row(s) have zero sales.")
    for label, c in non_numeric.items():
        if c:
            add("warning", f"{label}: {c:,} value(s) are not numeric and will be treated as missing.")
    valid_sales = sales.dropna()
    if len(valid_sales) > 20:
        q1, q3 = valid_sales.quantile([0.25, 0.75])
        iqr = q3 - q1
        extreme = int((valid_sales > q3 + 100 * iqr).sum()) if iqr > 0 else 0
        if extreme:
            add("info", f"{extreme:,} row(s) have extremely large sales values (more than 100x the IQR above the 75th percentile). Please check they are correct.")
    ok_dates = dates.dropna()
    if len(ok_dates) and (ok_dates.max() - ok_dates.min()).days < 60:
        add("warning", "The data covers less than two months. Forecasting and seasonal analysis will be limited.")
    if len(ok_dates) and ok_dates.max() > pd.Timestamp.today() + pd.Timedelta(days=366):
        add("warning", "Some dates are more than a year in the future - the date format may have been misread.")
    if not issues:
        add("success", "No data quality problems were detected.")
    return QualityReport(
        n_rows=n, n_cols=raw.shape[1],
        date_min=ok_dates.min() if len(ok_dates) else None, date_max=ok_dates.max() if len(ok_dates) else None,
        missing=missing, n_duplicates=int(dup.sum()), n_invalid_dates=int(inv_date.sum()),
        n_invalid_sales=int(inv_sales.sum()), n_negative_sales=int(neg.sum()), n_zero_sales=int(zero.sum()),
        non_numeric=non_numeric, issues=issues, problem_records=problems, date_note=date_note,
    )
