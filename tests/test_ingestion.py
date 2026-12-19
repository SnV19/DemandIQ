import io

import pandas as pd
import pytest

from demandiq import ingest
from demandiq.ingest import IngestError, excel_sheets, read_table

CSV = "Date,Sales,Region\n2024-01-01,10.5,N\n2024-01-02,20,S\n"


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_delimiters_are_detected(sep):
    df = read_table(CSV.replace(",", sep).encode(), "x.csv")
    assert list(df.columns) == ["Date", "Sales", "Region"] and len(df) == 2


def test_encodings_utf8_bom_and_latin1():
    txt = "Date,Sales,Product\n2024-01-01,5,Caf\u00e9\n2024-01-02,6,Cr\u00e8me\n"
    assert read_table(txt.encode("utf-8-sig"), "a.csv")["Product"].iloc[0] == "Café"
    assert read_table(txt.encode("latin-1"), "a.csv")["Product"].iloc[1] == "Crème"


def test_excel_roundtrip_and_sheet_selection():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Date": ["2024-01-01"], "Sales": [1]}).to_excel(xw, sheet_name="One", index=False)
        pd.DataFrame({"Date": ["2024-02-01", "2024-02-02"], "Sales": [2, 3]}).to_excel(xw, sheet_name="Two", index=False)
    data = buf.getvalue()
    assert excel_sheets(data) == ["One", "Two"]
    assert len(read_table(data, "w.xlsx", "Two")) == 2
    assert len(read_table(data, "w.xlsx")) == 1


def test_duplicate_and_unnamed_columns_are_made_unique():
    df = read_table(b"Sales,Sales,\n1,2,3\n4,5,6\n", "d.csv")
    assert len(set(df.columns)) == 3


@pytest.mark.parametrize("name,expect", [
    ("empty.csv", "empty"), ("malformed_binary.csv", "binary"), ("header_only.csv", "no usable"),
    ("corrupt.xlsx", "could not be read"), ("legacy.xls", "Unsupported"),
])
def test_malformed_files_give_friendly_errors(data_dir, name, expect):
    with pytest.raises(IngestError) as e:
        read_table((data_dir / name).read_bytes(), name)
    assert expect.lower() in str(e.value).lower()


def test_unsupported_extension():
    with pytest.raises(IngestError):
        read_table(b"a,b\n1,2", "notes.txt")


def test_size_and_row_limits(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_FILE_MB", 0)
    with pytest.raises(IngestError, match="MB"):
        read_table(CSV.encode(), "big.csv")
    monkeypatch.undo()
    monkeypatch.setattr(ingest, "MAX_ROWS", 1)
    with pytest.raises(IngestError, match="rows"):
        read_table(CSV.encode(), "long.csv")


def test_uploaded_content_is_never_executed():
    evil = 'Date,Sales\n2024-01-01,"=cmd|\' /C calc\'!A0"\n__import__("os").system("echo hi"),5\n'.encode()
    df = read_table(evil, "evil.csv")  # parsed purely as data
    assert len(df) == 2
