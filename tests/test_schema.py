import pandas as pd
import pytest

from demandiq.schema import FIELD_SPECS, detect_mapping, suggestions_to_mapping, validate_mapping
from conftest import load_file


def mapping_of(df):
    return suggestions_to_mapping(detect_mapping(df))


def test_superstore_columns(sample_ds):
    m = sample_ds.mapping
    assert (m["date"], m["sales"], m["product"], m["category"], m["region"], m["customer"], m["order_id"]) == \
           ("Order Date", "Sales", "Product Name", "Category", "Region", "Customer ID", "Order ID")
    assert m["quantity"] is None and m["profit"] is None


def test_renamed_columns_are_mapped():
    m = mapping_of(load_file("renamed_columns.csv"))
    assert m == {"date": "Transaction Date", "sales": "Revenue", "quantity": "Units Sold", "product": "Product Name", "category": "Product Category",
                 "region": "Territory", "customer": "Client ID", "order_id": "Invoice No", "profit": None}


@pytest.mark.parametrize("cols,field,expected", [
    (["Invoice Date", "Total Amount"], "date", "Invoice Date"), (["Date", "Total Amount"], "sales", "Total Amount"),
    (["Date", "Revenue", "Qty"], "quantity", "Qty"), (["Date", "Revenue", "SKU"], "product", "SKU"),
    (["Date", "Revenue", "Location"], "region", "Location"), (["Date", "Revenue", "Net Profit"], "profit", "Net Profit"),
    (["Date", "Revenue", "Transaction ID"], "order_id", "Transaction ID"), (["Date", "Revenue", "Item"], "product", "Item"),
])
def test_synonyms(cols, field, expected):
    df = pd.DataFrame({c: (["2024-01-01", "2024-01-02"] if "ate" in c else [1.0, 2.0] if c in ("Total Amount", "Revenue", "Qty", "Net Profit") else ["a", "b"]) for c in cols})
    assert mapping_of(df)[field] == expected


def test_decoys_are_not_chosen():
    df = pd.DataFrame({"Ship Date": ["2024-01-05"] * 3, "Order Date": ["2024-01-01"] * 3, "Sales Rep": ["Ann", "Bob", "Cy"], "Row ID": [1, 2, 3],
                       "Unit Price": [5.0, 6.0, 7.0], "Sales": [10.0, 20.0, 30.0], "Profit": [1.0, 2.0, 3.0]})
    m = mapping_of(df)
    assert m["date"] == "Order Date" and m["sales"] == "Sales" and m["profit"] == "Profit"


def test_one_column_never_used_twice():
    m = mapping_of(load_file("renamed_columns.csv"))
    used = [c for c in m.values() if c]
    assert len(used) == len(set(used))


def test_required_missing_is_reported():
    df = pd.DataFrame({"Foo": [1, 2], "Bar": ["a", "b"]})
    problems = validate_mapping(mapping_of(df), df)
    assert any("Date" in p for p in problems) and any("Sales" in p for p in problems)


def test_validate_mapping_catches_duplicates_and_unknown_columns():
    df = pd.DataFrame({"d": ["2024-01-01"], "s": [1.0]})
    assert any("more than one" in p for p in validate_mapping({"date": "d", "sales": "d"}, df))
    assert any("does not exist" in p for p in validate_mapping({"date": "d", "sales": "zzz"}, df))
    assert validate_mapping({"date": "d", "sales": "s"}, df) == []


def test_all_fields_have_specs():
    assert set(FIELD_SPECS) == {"date", "sales", "quantity", "product", "category", "region", "customer", "order_id", "profit"}
    assert {f for f, s in FIELD_SPECS.items() if s["required"]} == {"date", "sales"}
