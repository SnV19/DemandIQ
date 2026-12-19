"""Regenerates the small synthetic test datasets in tests/test_datasets (deterministic, no real customer data).

Run:  python tests/make_datasets.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "test_datasets"
OUT.mkdir(exist_ok=True)


def monthly_base(rng, n_months=36, start="2021-01-01"):
    idx = pd.date_range(start, periods=n_months, freq="MS")
    trend = 1000 + 12 * np.arange(n_months)
    season = 250 * np.sin(2 * np.pi * (idx.month - 1) / 12)
    return idx, trend + season


def retail_orders(rng, n_months=36, start="2021-01-01", stores=("North", "South", "East"), cats=("Toys", "Books", "Garden"), n_products=24, n_customers=60):
    """Order lines spread over the months, with revenue following trend + seasonality."""
    idx, level = monthly_base(rng, n_months, start)
    rows, oid = [], 1000
    for d, lv in zip(idx, level):
        n_orders = int(lv / 25)
        for _ in range(n_orders):
            oid += 1
            day = d + pd.Timedelta(days=int(rng.integers(0, d.days_in_month)))
            c = rng.integers(0, n_customers)
            for _ in range(rng.integers(1, 3)):
                p = rng.integers(0, n_products)
                qty = int(rng.integers(1, 6))
                price = 8 + 3 * (p % 7)
                rows.append((day, oid, f"C{c:03d}", f"P{p:02d} item", cats[p % len(cats)], stores[(c + p) % len(stores)], qty, round(qty * price * float(rng.uniform(0.9, 1.1)), 2)))
    return pd.DataFrame(rows, columns=["date", "order", "cust", "prod", "cat", "store", "qty", "rev"])


def main() -> None:
    rng = np.random.default_rng(7)
    base = retail_orders(rng)

    # 1. Different column names (semicolon CSV, day-first dates, text currency amounts)
    d1 = pd.DataFrame({"Transaction Date": base["date"].dt.strftime("%d/%m/%Y"), "Invoice No": base["order"], "Client ID": base["cust"], "Product Name": base["prod"],
                       "Product Category": base["cat"], "Territory": base["store"], "Units Sold": base["qty"], "Revenue": base["rev"]})
    d1.to_csv(OUT / "renamed_columns.csv", index=False, sep=";")
    d1.to_excel(OUT / "renamed_columns.xlsx", index=False)

    # 2. Only the two required columns
    base[["date", "rev"]].rename(columns={"date": "Date", "rev": "Amount"}).assign(Date=lambda d: d["Date"].dt.strftime("%Y-%m-%d")).to_csv(OUT / "minimal_date_amount.csv", index=False)

    # 3. Structurally different: daily store-level data with profit, no category/customer/order id
    days = pd.date_range("2022-01-01", periods=420, freq="D")
    rows = []
    for d in days:
        for store in ("Downtown", "Airport", "Mall"):
            base_v = 400 + 120 * (d.dayofweek >= 5) + 30 * np.sin(2 * np.pi * d.dayofyear / 365) + 40 * ("Mall" == store)
            rev = max(20.0, base_v + rng.normal(0, 35))
            rows.append((d, store, f"SKU-{rng.integers(1, 15):02d}", int(rev // 9), round(rev, 2), round(rev * rng.uniform(0.18, 0.32), 2)))
    d3 = pd.DataFrame(rows, columns=["Sale Date", "Location", "SKU", "Qty", "Net Sales", "Net Profit"])
    d3.to_csv(OUT / "daily_store_profit.csv", index=False)

    # 4. Missing values everywhere (+ a few missing dates and sales)
    d4 = d1.copy()
    for col, frac in (("Territory", 0.1), ("Product Category", 0.08), ("Client ID", 0.05), ("Units Sold", 0.07), ("Revenue", 0.02), ("Transaction Date", 0.01)):
        d4.loc[d4.sample(frac=frac, random_state=3).index, col] = np.nan
    d4.to_csv(OUT / "missing_values.csv", index=False, sep=";")

    # 5. Invalid data: bad dates, text sales, currency strings, duplicates, negatives
    d5 = base.head(400).copy()
    d5["date"] = d5["date"].dt.strftime("%Y-%m-%d")
    d5.loc[[3, 40, 77], "date"] = ["not a date", "31/31/2020", "??"]
    d5["rev"] = d5["rev"].astype(object)
    d5.loc[[5, 6], "rev"] = ["n/a", "abc"]
    d5.loc[[10, 11], "rev"] = ["$1,234.50", "(120.00)"]
    d5 = pd.concat([d5, d5.iloc[[20, 21, 22]]], ignore_index=True)  # exact duplicates
    d5.rename(columns={"date": "Date", "rev": "Sales"}).to_csv(OUT / "invalid_values.csv", index=False)

    # 6. Short history (7 months) for insufficient-data handling
    base[base["date"] < "2021-08-01"][["date", "rev"]].rename(columns={"date": "Date", "rev": "Revenue"}).to_csv(OUT / "short_history.csv", index=False)

    # 7. Malformed files
    (OUT / "malformed_binary.csv").write_bytes(bytes(range(256)) * 20)
    (OUT / "empty.csv").write_bytes(b"")
    (OUT / "header_only.csv").write_text("Date,Sales\n")
    (OUT / "corrupt.xlsx").write_bytes(b"PK\x03\x04 this is not a real workbook")
    (OUT / "legacy.xls").write_bytes(b"\xd0\xcf\x11\xe0 legacy")

    # 8. Series with 3 known injected anomalies (monthly, 48 points) - used by the anomaly tests
    idx = pd.date_range("2019-01-01", periods=48, freq="MS")
    y = 1000 + 8 * np.arange(48) + 300 * np.sin(2 * np.pi * np.arange(48) / 12) + rng.normal(0, 40, 48)
    y[[10, 25, 40]] += [650, -700, 700]
    pd.DataFrame({"Date": idx.strftime("%Y-%m-%d"), "Sales": y.round(2)}).to_csv(OUT / "injected_anomalies.csv", index=False)
    print("written:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
