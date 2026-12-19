"""Descriptive analytics computed from the (filtered) processed dataset. Every function only uses columns that exist."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import aggregate_series
from .utils import fmt_money, fmt_num

OPTIONAL = ("Quantity", "Product", "Category", "Region", "Customer", "OrderID", "Profit")


def has(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns and bool(df[col].notna().any())


def available_fields(df: pd.DataFrame) -> dict[str, bool]:
    return {c: has(df, c) for c in OPTIONAL}


# ----------------------------------------------------------------------------- KPIs
def kpis(df: pd.DataFrame, currency: str = "") -> list[dict]:
    """Only KPIs supported by the dataset are returned."""
    if df.empty:
        return []
    total = float(df["Sales"].sum())
    out = [{"label": "Total Sales", "value": fmt_money(total, currency), "help": f"Exact: {total:,.2f}"}]
    if has(df, "OrderID"):
        n_orders = int(df["OrderID"].nunique())
        out.append({"label": "Orders", "value": f"{n_orders:,}", "help": "Distinct order / transaction IDs"})
        out.append({"label": "Avg Order Value", "value": fmt_money(total / max(n_orders, 1), currency, 2), "help": "Total sales / orders"})
    else:
        out.append({"label": "Transactions", "value": f"{len(df):,}", "help": "Rows in the dataset (no order ID column was mapped)"})
        out.append({"label": "Avg Transaction", "value": fmt_money(total / max(len(df), 1), currency, 2), "help": "Total sales / rows"})
    if has(df, "Quantity"):
        out.append({"label": "Units Sold", "value": fmt_num(float(df["Quantity"].sum())), "help": "Sum of the quantity column"})
    if has(df, "Product"):
        out.append({"label": "Products", "value": f"{df['Product'].nunique():,}", "help": "Distinct products"})
    if has(df, "Customer"):
        out.append({"label": "Customers", "value": f"{df['Customer'].nunique():,}", "help": "Distinct customers"})
    if has(df, "Profit"):
        profit = float(df["Profit"].sum())
        out.append({"label": "Total Profit", "value": fmt_money(profit, currency), "help": f"Exact: {profit:,.2f}"})
        if total:
            out.append({"label": "Profit Margin", "value": f"{profit / total * 100:.1f}%", "help": "Total profit / total sales"})
    return out


# ----------------------------------------------------------------------------- time analysis
def sales_series(df: pd.DataFrame, freq: str) -> tuple[pd.Series, list[str]]:
    s, info = aggregate_series(df, freq, "Sales", fill="zero", trim_partial=False)
    return s, info.notes


def growth_table(s: pd.Series, freq: str) -> pd.DataFrame:
    lag_yoy = {"M": 12, "W": 52, "D": 365}[freq]
    roll = {"M": 3, "W": 4, "D": 7}[freq]
    t = pd.DataFrame({"Date": s.index, "Sales": s.to_numpy()})
    prev = s.shift(1).replace(0, np.nan)
    t["Change vs prior period %"] = ((s - s.shift(1)) / prev * 100).to_numpy()
    yoy_base = s.shift(lag_yoy).replace(0, np.nan)
    t["Change vs same period last year %"] = ((s - s.shift(lag_yoy)) / yoy_base * 100).to_numpy()
    t[f"Rolling avg ({roll})"] = s.rolling(roll, min_periods=1).mean().to_numpy()
    return t


def seasonal_profile(df: pd.DataFrame) -> pd.DataFrame | None:
    """Average sales by calendar month using complete months only; needs >= 2 distinct years."""
    s, _ = aggregate_series(df, "M", "Sales", fill="zero", trim_partial=True)
    if len(s) < 24:
        return None
    prof = s.groupby(s.index.month).mean()
    out = pd.DataFrame({"Month": prof.index, "Average monthly sales": prof.values})
    out["Index vs overall (100 = average)"] = out["Average monthly sales"] / out["Average monthly sales"].mean() * 100
    out["Month name"] = pd.to_datetime(out["Month"], format="%m").dt.strftime("%b")
    return out


def year_over_year(s: pd.Series) -> pd.DataFrame | None:
    """Monthly series pivoted into year columns (for overlaid year lines). Needs >= 13 months."""
    if len(s) < 13:
        return None
    t = pd.DataFrame({"Year": s.index.year, "Month": s.index.month, "Sales": s.to_numpy()})
    return t.pivot_table(index="Month", columns="Year", values="Sales", aggfunc="sum")


# ----------------------------------------------------------------------------- groups
def contribution(df: pd.DataFrame, col: str, value: str = "Sales") -> pd.DataFrame:
    g = df.groupby(col)[value].sum().sort_values(ascending=False)
    total = g.sum()
    out = g.reset_index()
    out.columns = [col, value]
    out["Share %"] = out[value] / total * 100 if total else np.nan
    out["Cumulative share %"] = out["Share %"].cumsum()
    return out


def top_items(df: pd.DataFrame, col: str, by: str = "Sales", n: int = 10, ascending: bool = False) -> pd.DataFrame:
    g = df.groupby(col)[by].sum().sort_values(ascending=ascending).head(n)
    return g.reset_index()


def group_trend(df: pd.DataFrame, col: str, freq: str = "M", top_n: int = 6) -> pd.DataFrame:
    top = df.groupby(col)["Sales"].sum().nlargest(top_n).index
    sub = df[df[col].isin(top)].copy()
    sub["Period"] = sub["Date"].dt.to_period({"M": "M", "W": "W-SUN", "D": "D"}[freq]).dt.start_time
    return sub.groupby(["Period", col])["Sales"].sum().reset_index()


def period_growth(df: pd.DataFrame, col: str, min_prev_share: float = 0.0) -> tuple[pd.DataFrame | None, str]:
    """Growth of each group: last 12 months vs the 12 months before; falls back to second half vs first half."""
    end = df["Date"].max().normalize()
    span_days = (end - df["Date"].min().normalize()).days + 1
    if span_days >= 2 * 365 - 5:
        cur_start, prev_start = end - pd.Timedelta(days=364), end - pd.Timedelta(days=729)
        cur = df[df["Date"] >= cur_start]
        prev = df[(df["Date"] >= prev_start) & (df["Date"] < cur_start)]
        basis = f"last 12 months ({cur_start:%b %Y}-{end:%b %Y}) vs the previous 12 months"
    elif span_days >= 180:
        mid = df["Date"].min().normalize() + (end - df["Date"].min().normalize()) / 2
        cur, prev = df[df["Date"] > mid], df[df["Date"] <= mid]
        basis = "second half of the period vs the first half"
    else:
        return None, "Less than six months of data - growth rates are not reliable."
    t = pd.DataFrame({"Current": cur.groupby(col)["Sales"].sum(), "Previous": prev.groupby(col)["Sales"].sum()}).fillna(0.0)
    prev_months = prev.assign(_m=prev["Date"].dt.to_period("M")).groupby(col)["_m"].nunique()
    t["Previous active months"] = prev_months.reindex(t.index).fillna(0).astype(int)
    t = t[t["Previous"] > 0]
    t["Growth %"] = (t["Current"] - t["Previous"]) / t["Previous"] * 100
    return t.reset_index().rename(columns={"index": col}).sort_values("Growth %", ascending=False), basis


def pareto(df: pd.DataFrame, col: str) -> dict:
    g = df.groupby(col)["Sales"].sum().sort_values(ascending=False)
    g = g[g > 0]
    if g.empty:
        return {}
    cum = g.cumsum() / g.sum()
    n80 = int((cum < 0.8).sum() + 1)
    top10 = max(1, int(np.ceil(len(g) * 0.1)))
    return {"n_items": len(g), "n_for_80": n80, "pct_items_for_80": n80 / len(g) * 100, "top10pct_share": float(g.iloc[:top10].sum() / g.sum() * 100)}


def demand_variability(df: pd.DataFrame, col: str, min_active: int = 6, top: int = 5) -> pd.DataFrame | None:
    """Coefficient of variation of monthly sales for items active in at least `min_active` months."""
    d = df[["Date", col, "Sales"]].copy()
    d["P"] = d["Date"].dt.to_period("M").dt.start_time
    mat = d.pivot_table(index=col, columns="P", values="Sales", aggfunc="sum", fill_value=0.0)
    if mat.shape[1] < 12:
        return None
    active = (mat != 0).sum(axis=1)
    mat = mat[active >= min_active]
    if mat.empty:
        return None
    cv = (mat.std(axis=1, ddof=0) / mat.mean(axis=1)).sort_values(ascending=False)
    return pd.DataFrame({col: cv.index, "Demand CV": cv.values, "Total sales": mat.sum(axis=1).reindex(cv.index).values}).head(top)


# ----------------------------------------------------------------------------- customers / profit
def customer_stats(df: pd.DataFrame) -> dict | None:
    if not has(df, "Customer"):
        return None
    g = df.groupby("Customer")
    spend = g["Sales"].sum()
    orders = g["OrderID"].nunique() if has(df, "OrderID") else g["Date"].nunique()
    top_n = max(1, int(np.ceil(len(spend) * 0.1)))
    return {
        "n_customers": int(len(spend)), "repeat_customers": int((orders >= 2).sum()),
        "repeat_rate": float((orders >= 2).mean() * 100), "avg_spend": float(spend.mean()),
        "median_spend": float(spend.median()), "avg_orders": float(orders.mean()),
        "top10_share": float(spend.sort_values(ascending=False).iloc[:top_n].sum() / spend.sum() * 100) if spend.sum() else np.nan,
        "frequency_basis": "orders" if has(df, "OrderID") else "distinct purchase dates",
        "spend": spend.sort_values(ascending=False), "orders": orders,
    }


def profit_by(df: pd.DataFrame, col: str) -> pd.DataFrame | None:
    if not has(df, "Profit") or col not in df.columns:
        return None
    t = df.groupby(col).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    t["Margin %"] = np.where(t["Sales"] != 0, t["Profit"] / t["Sales"] * 100, np.nan)
    return t.reset_index().sort_values("Profit", ascending=False)


def high_revenue_low_profit(df: pd.DataFrame, col: str = "Product", top_share: float = 0.25) -> pd.DataFrame | None:
    t = profit_by(df, col)
    if t is None or len(t) < 8:
        return None
    cutoff = t["Sales"].quantile(1 - top_share)
    overall = df["Profit"].sum() / df["Sales"].sum() * 100 if df["Sales"].sum() else 0
    sel = t[(t["Sales"] >= cutoff) & (t["Margin %"] < min(overall / 2, 5))]
    return sel.sort_values("Margin %").head(15)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame | None:
    cols = [c for c in ("Sales", "Quantity", "Profit") if has(df, c)]
    if len(cols) < 2:
        return None
    return df[cols].corr(numeric_only=True)
