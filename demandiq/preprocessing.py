"""Cleaning, type conversion and time-based aggregation.

Principles: the original upload is never modified; every removed row is logged with a reason;
assumptions (e.g. treating empty periods as zero sales) are returned to the caller so the UI can show them.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .utils import FREQ_RULE, STD_COLS, get_logger

log = get_logger("preprocessing")

_CURRENCY_RE = re.compile(r"[^\d\-\+\.\,eE\(\)]")
_DATE_PARTS_RE = re.compile(r"^\s*(\d{1,2})[/\.\-](\d{1,2})[/\.\-](\d{2,4})")


# ----------------------------------------------------------------------------- coercion helpers
def coerce_numeric(s: pd.Series) -> pd.Series:
    """Convert a column to float, understanding strings like '$1,234.50', '(120)' and '1.234,50'."""
    if pd.api.types.is_bool_dtype(s):
        return pd.Series(np.nan, index=s.index, dtype="float64")
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype("float64")
    txt = s.astype("string").str.strip()
    neg = txt.str.match(r"^\(.*\)$").fillna(False).astype(bool)
    txt = txt.str.replace(_CURRENCY_RE, "", regex=True).str.replace("(", "", regex=False).str.replace(")", "", regex=False)
    # European style 1.234,56 -> 1234.56 (only when comma is the last separator and followed by 1-2 digits)
    euro = txt.str.match(r"^-?\d{1,3}(\.\d{3})+,\d{1,2}$").fillna(False).astype(bool)
    txt = txt.where(~euro, txt.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    txt = txt.str.replace(",", "", regex=False)
    out = pd.to_numeric(txt, errors="coerce").astype("float64")
    out = out.where(~neg, -out.abs())
    return out


def _detect_dayfirst(strings: pd.Series) -> bool | None:
    """Look at dd/mm/yyyy-like strings. True = day first, False = month first, None = ambiguous."""
    samp = strings.dropna().astype(str)
    if len(samp) > 5000:
        samp = samp.sample(5000, random_state=0)
    first_gt12 = second_gt12 = 0
    for v in samp:
        m = _DATE_PARTS_RE.match(v)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        first_gt12 += a > 12
        second_gt12 += b > 12
    if first_gt12 and not second_gt12:
        return True
    if second_gt12 and not first_gt12:
        return False
    return None


def parse_dates(s: pd.Series, date_format: str = "auto") -> tuple[pd.Series, str]:
    """Parse a column to datetime. date_format: 'auto' | 'day_first' | 'month_first'.

    Returns (parsed series with NaT for failures, human-readable note about what was assumed).
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        out = pd.to_datetime(s, errors="coerce")
        return out.dt.tz_localize(None) if getattr(out.dt, "tz", None) is not None else out, "Dates were already stored as date values."
    if pd.api.types.is_numeric_dtype(s):
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]"), "Date column is numeric and could not be interpreted as dates."
    txt = s.astype("string").str.strip()
    note = ""
    if date_format == "day_first":
        dayfirst, note = True, "Dates read as day-first (DD/MM/YYYY) as selected."
    elif date_format == "month_first":
        dayfirst, note = False, "Dates read as month-first (MM/DD/YYYY) as selected."
    else:
        det = _detect_dayfirst(txt)
        if det is None:
            dayfirst = False
            note = "Date order (DD/MM vs MM/DD) could not be determined from the values; month-first was assumed. Change this in the configuration if it is wrong."
            if not txt.dropna().astype(str).str.match(_DATE_PARTS_RE).any():
                note = "Dates were parsed automatically (ISO or text format)."
        else:
            dayfirst = det
            note = "Dates detected as day-first (DD/MM/YYYY)." if det else "Dates detected as month-first (MM/DD/YYYY)."
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(txt, dayfirst=dayfirst, errors="coerce")
        # A consistent format parses fast; if too many failures, retry element-wise with mixed formats.
        nn = txt.notna().sum()
        if nn and parsed.notna().sum() < 0.99 * nn:
            mixed = pd.to_datetime(txt, dayfirst=dayfirst, errors="coerce", format="mixed")
            if mixed.notna().sum() > parsed.notna().sum():
                parsed = mixed
    return parsed, note


# ----------------------------------------------------------------------------- dataset preparation
@dataclass
class PreparedData:
    clean: pd.DataFrame
    removed: pd.DataFrame            # rows dropped, with a 'Reason' column and original index in 'SourceRow'
    log: list[str] = field(default_factory=list)
    n_raw: int = 0
    n_clean: int = 0
    date_note: str = ""


DEFAULT_OPTIONS = {
    "date_format": "auto",         # auto | day_first | month_first
    "drop_duplicates": True,       # remove exact duplicate rows
    "negative_sales": "keep",      # keep | exclude
    "currency": "",
}


def prepare(raw: pd.DataFrame, mapping: dict[str, str | None], options: dict | None = None) -> PreparedData:
    """Build the processed dataset from the raw upload. The raw DataFrame is not modified."""
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    log_lines: list[str] = []
    df = raw.copy()
    df["__src__"] = np.arange(len(df))
    removed_parts: list[pd.DataFrame] = []

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal df
        mask = mask.fillna(False)
        n = int(mask.sum())
        if n:
            part = raw.iloc[df.loc[mask, "__src__"].to_numpy()].copy()
            part.insert(0, "Reason", reason)
            part.insert(0, "SourceRow", df.loc[mask, "__src__"].to_numpy() + 1)
            removed_parts.append(part)
            df = df.loc[~mask]
            log_lines.append(f"Removed {n:,} row(s): {reason.lower()}.")

    # --- required fields
    dates, date_note = parse_dates(df[mapping["date"]], opts["date_format"])
    sales = coerce_numeric(df[mapping["sales"]])
    df["__date__"], df["__sales__"] = dates, sales
    drop(df["__date__"].isna(), "Missing or invalid date")
    drop(df["__sales__"].isna(), "Missing or non-numeric sales value")
    if opts["negative_sales"] == "exclude":
        drop(df["__sales__"] < 0, "Negative sales value (excluded by setting)")

    # --- exact duplicates (compared on the original columns)
    if opts["drop_duplicates"] and len(df):
        dup = raw.iloc[df["__src__"].to_numpy()].duplicated(keep="first")
        dup.index = df.index
        drop(dup, "Exact duplicate row")

    # --- assemble standard columns
    out = pd.DataFrame({STD_COLS["date"]: df["__date__"], STD_COLS["sales"]: df["__sales__"]}, index=df.index)
    for key in ("quantity", "profit"):
        col = mapping.get(key)
        if col:
            vals = coerce_numeric(df[col])
            bad = int(vals.isna().sum() - df[col].isna().sum())
            if bad > 0:
                log_lines.append(f"{STD_COLS[key]}: {bad:,} non-numeric value(s) were treated as missing (kept in the row).")
            out[STD_COLS[key]] = vals
    for key in ("product", "category", "region", "customer", "order_id"):
        col = mapping.get(key)
        if col:
            txt = df[col].astype("string").str.strip()
            txt = txt.mask(txt == "")
            miss = int(txt.isna().sum())
            if miss:
                log_lines.append(f"{STD_COLS[key]}: {miss:,} missing value(s) were labelled 'Unknown' (rows kept).")
            out[STD_COLS[key]] = txt.fillna("Unknown").astype(str)
    mapped_cols = {c for c in mapping.values() if c}
    for c in raw.columns:
        if c not in mapped_cols:
            name = c if c not in out.columns else f"{c} (original)"
            out[name] = df[c]
    out["SourceRow"] = df["__src__"].to_numpy() + 1
    out = out.sort_values(STD_COLS["date"], kind="mergesort").reset_index(drop=True)

    removed = pd.concat(removed_parts, ignore_index=True) if removed_parts else pd.DataFrame(columns=["SourceRow", "Reason"])
    if not log_lines:
        log_lines.append("No rows had to be removed.")
    n_neg = int((out[STD_COLS["sales"]] < 0).sum())
    if n_neg and opts["negative_sales"] == "keep":
        log_lines.append(f"{n_neg:,} row(s) have negative sales (possibly returns/refunds); they were kept.")
    return PreparedData(out, removed, log_lines, n_raw=len(raw), n_clean=len(out), date_note=date_note)


# ----------------------------------------------------------------------------- aggregation
_PARTIAL_TOLERANCE_DAYS = {"M": 3, "W": 1, "D": 0}


@dataclass
class SeriesInfo:
    freq: str
    n_periods: int
    n_filled: int = 0
    dropped_first: bool = False
    dropped_last: bool = False
    fill: str = "zero"
    notes: list[str] = field(default_factory=list)


def _period_start(ts: pd.Series, freq: str) -> pd.Series:
    if freq == "M":
        return ts.dt.to_period("M").dt.start_time
    if freq == "W":
        return (ts - pd.to_timedelta(ts.dt.dayofweek, unit="D")).dt.normalize()
    return ts.dt.normalize()


def _period_end(start: pd.Timestamp, freq: str) -> pd.Timestamp:
    if freq == "M":
        return start + pd.offsets.MonthEnd(0)
    if freq == "W":
        return start + pd.Timedelta(days=6)
    return start


def aggregate_series(
    df: pd.DataFrame,
    freq: str = "M",
    value: str = "Sales",
    how: str = "sum",
    fill: str = "zero",
    trim_partial: bool = True,
) -> tuple[pd.Series, SeriesInfo]:
    """Aggregate transactions to a regular time series.

    fill: 'zero' (periods without transactions = no sales) or 'interpolate' (linear).
    trim_partial: drop first/last period if the data does not cover (almost) all of it.
    """
    if df.empty:
        return pd.Series(dtype="float64"), SeriesInfo(freq, 0, notes=["No data available."])
    d = df[["Date", value]].copy()
    d["__p__"] = _period_start(d["Date"], freq)
    g = d.groupby("__p__")[value]
    agg = g.sum() if how == "sum" else g.mean()
    first_day, last_day = d["Date"].min().normalize(), d["Date"].max().normalize()
    info = SeriesInfo(freq, 0, fill=fill)
    if trim_partial and freq != "D" and len(agg) > 1:
        tol = pd.Timedelta(days=_PARTIAL_TOLERANCE_DAYS[freq])
        last_start = agg.index.max()
        if last_day < _period_end(last_start, freq) - tol:
            agg = agg.drop(last_start)
            info.dropped_last = True
            info.notes.append(f"The last {('month' if freq == 'M' else 'week')} ({last_start:%Y-%m-%d}) is incomplete in the data and was excluded so it is not mistaken for a sales drop.")
        first_start = agg.index.min() if len(agg) else None
        if first_start is not None and len(agg) > 1 and first_day > first_start + tol:
            agg = agg.drop(first_start)
            info.dropped_first = True
            info.notes.append(f"The first {('month' if freq == 'M' else 'week')} ({first_start:%Y-%m-%d}) is incomplete in the data and was excluded.")
    full = pd.date_range(agg.index.min(), agg.index.max(), freq=FREQ_RULE[freq])
    n_missing = len(full.difference(agg.index))
    agg = agg.reindex(full)
    if n_missing:
        info.n_filled = n_missing
        if fill == "interpolate":
            agg = agg.interpolate(limit_direction="both")
            info.notes.append(f"{n_missing} period(s) with no transactions were filled by linear interpolation.")
        else:
            agg = agg.fillna(0.0)
            info.notes.append(f"{n_missing} period(s) with no transactions were treated as zero sales.")
    agg.index.name = "Date"
    agg.name = value
    info.n_periods = len(agg)
    return agg.astype(float), info
