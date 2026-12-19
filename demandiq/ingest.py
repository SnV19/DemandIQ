"""Safe reading of uploaded CSV / XLSX files into DataFrames.

Uploaded bytes are only parsed as data (never executed) and are never written to disk.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pandas as pd

from .utils import MAX_FILE_MB, MAX_ROWS, get_logger

log = get_logger("ingest")

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}
_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


class IngestError(Exception):
    """Raised with a user-friendly message when a file cannot be read."""


def _check_size(data: bytes) -> None:
    if len(data) == 0:
        raise IngestError("The uploaded file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise IngestError(
            f"The file is {len(data) / 1024 / 1024:.1f} MB. DemandIQ currently supports files up to "
            f"{MAX_FILE_MB} MB. Please aggregate or filter the data and try again."
        )


def _extension(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def excel_sheets(data: bytes) -> list[str]:
    try:
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        names = list(wb.sheetnames)
        wb.close()
        return names
    except Exception as exc:  # noqa: BLE001 - convert any parser error to a friendly message
        raise IngestError(f"Could not open the Excel file. It may be corrupted or password protected ({type(exc).__name__}).") from exc


def _sniff_delimiter(text: str) -> str:
    sample = text[:20000]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {d: sample.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _read_csv(data: bytes) -> pd.DataFrame:
    if b"\x00" in data[:4096]:
        raise IngestError("This does not look like a text CSV file (binary content detected). If it is an Excel file, save it as .xlsx.")
    last_error: Exception | None = None
    for enc in _ENCODINGS:
        try:
            text = data[:50000].decode(enc)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        sep = _sniff_delimiter(text)
        try:
            return pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc, low_memory=False)
        except (pd.errors.ParserError, UnicodeDecodeError) as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise IngestError("The CSV file has no data.") from exc
    raise IngestError(f"The CSV file could not be parsed ({type(last_error).__name__}). Check that it is a valid comma/semicolon/tab separated file.")


def _read_excel(data: bytes, sheet: str | int | None) -> pd.DataFrame:
    if data[:2] != b"PK":
        raise IngestError("This is not a valid .xlsx file. Legacy .xls files are not supported - please re-save the workbook as .xlsx.")
    try:
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0, engine="openpyxl")
    except ValueError as exc:
        raise IngestError(f"Could not read the selected sheet: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise IngestError(f"The Excel file could not be read ({type(exc).__name__}). It may be corrupted or password protected.") from exc


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    if df.empty:
        raise IngestError("The file contains no usable data rows.")
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        name = str(c).strip() or f"Column {i + 1}"
        if name.lower().startswith("unnamed:"):
            name = f"Column {i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols
    if df.shape[1] < 2:
        raise IngestError("The file has fewer than two columns. A sales dataset needs at least a date and a sales/revenue column. Check the delimiter.")
    if len(df) > MAX_ROWS:
        raise IngestError(f"The file has {len(df):,} rows. DemandIQ currently supports up to {MAX_ROWS:,} rows. Please filter or aggregate the data first.")
    return df.reset_index(drop=True)


def read_table(data: bytes, filename: str, sheet: str | int | None = None) -> pd.DataFrame:
    """Parse uploaded bytes into a DataFrame. Raises IngestError with a friendly message."""
    ext = _extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestError(f"Unsupported file type '{ext or 'unknown'}'. Please upload a .csv or .xlsx file.")
    _check_size(data)
    df = _read_csv(data) if ext == ".csv" else _read_excel(data, sheet)
    df = _tidy(df)
    log.info("Read %s: %d rows x %d columns", Path(filename).suffix, len(df), df.shape[1])
    return df
