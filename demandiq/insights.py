"""Rule-based business insights generated from computed results.

Every insight separates: an observed FACT (calculated), a possible INTERPRETATION (hypothesis) and a SUGGESTED ACTION.
Nothing is emitted unless the dataset supports it and the finding is non-trivial.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import analytics as an
from .utils import fmt_money, fmt_num


@dataclass
class Insight:
    topic: str
    title: str
    fact: str
    interpretation: str
    action: str


_PLURAL = {"Category": "categories", "Region": "regions"}


def _share_insight(df, col, label, currency) -> list[Insight]:
    out: list[Insight] = []
    if not an.has(df, col) or df[col].nunique() < 2:
        return out
    c = an.contribution(df, col)
    top, bottom = c.iloc[0], c.iloc[-1]
    conc = "relatively concentrated" if top["Share %"] >= 40 else "reasonably spread out"
    out.append(Insight(
        label, f"{top[col]} is the largest {label.lower()}",
        f"{top[col]} contributed {top['Share %']:.1f}% of total sales ({fmt_money(top['Sales'], currency)}). "
        f"The smallest, {bottom[col]}, contributed {bottom['Share %']:.1f}%.",
        f"Revenue is {conc} across {len(c)} {label.lower()} values." + (" A large share depends on a single group." if top["Share %"] >= 40 else ""),
        f"Monitor demand and stock for {top[col]} closely" + (f"; review whether {bottom[col]} needs promotion or rationalisation." if bottom["Share %"] < 10 and len(c) > 3 else "."),
    ))
    g, basis = an.period_growth(df, col)
    if g is not None and len(g) >= 2:
        best, worst = g.iloc[0], g.iloc[-1]
        if abs(best["Growth %"]) >= 5 or abs(worst["Growth %"]) >= 5:
            out.append(Insight(
                label, f"Growth differs across {_PLURAL.get(label, label.lower() + 's')}",
                f"Comparing the {basis}: {best[col]} changed by {best['Growth %']:+.1f}% and {worst[col]} by {worst['Growth %']:+.1f}%.",
                "Different growth rates can reflect shifting demand, pricing, availability or promotions - the data alone does not show which.",
                f"Investigate the drivers behind {worst[col]}'s trend" + (f" and consider replicating what works for {best[col]}." if best["Growth %"] > 0 else "."),
            ))
    return out


def generate(df: pd.DataFrame, freq: str = "M", currency: str = "", forecast=None, anomalies=None) -> list[Insight]:
    """forecast: (FutureForecast, BacktestResult|None, history Series) or None; anomalies: AnomalyResult or None."""
    ins: list[Insight] = []
    if df.empty:
        return ins
    total = float(df["Sales"].sum())

    # overall trend ----------------------------------------------------------------------------------------
    s, _ = an.sales_series(df, "M")
    span_days = (df["Date"].max() - df["Date"].min()).days
    if span_days >= 2 * 365 - 5:
        end = df["Date"].max().normalize()
        cur = df[df["Date"] > end - pd.Timedelta(days=365)]["Sales"].sum()
        prev = df[(df["Date"] > end - pd.Timedelta(days=730)) & (df["Date"] <= end - pd.Timedelta(days=365))]["Sales"].sum()
        if prev > 0:
            g = (cur - prev) / prev * 100
            ins.append(Insight(
                "Trend", "Overall sales trend",
                f"Sales in the last 12 months were {fmt_money(cur, currency)}, {g:+.1f}% versus the previous 12 months ({fmt_money(prev, currency)}).",
                "A sustained increase suggests growing demand; a decline may signal lost customers, pricing pressure or market changes." if abs(g) >= 3 else "Sales are broadly flat year over year.",
                "Use the forecast page to see whether this trend is expected to continue." if abs(g) >= 3 else "Focus on mix and margin improvements rather than volume."))

    # seasonality ------------------------------------------------------------------------------------------
    prof = an.seasonal_profile(df)
    if prof is not None:
        hi, lo = prof.loc[prof["Index vs overall (100 = average)"].idxmax()], prof.loc[prof["Index vs overall (100 = average)"].idxmin()]
        if hi["Index vs overall (100 = average)"] >= 115:
            ins.append(Insight(
                "Seasonality", "Clear seasonal peak",
                f"{hi['Month name']} is the strongest month, averaging {hi['Index vs overall (100 = average)'] - 100:.0f}% above the average month; "
                f"{lo['Month name']} is the weakest at {100 - lo['Index vs overall (100 = average)']:.0f}% below.",
                "Recurring peaks usually reflect seasonal demand, holidays or planned promotions (an assumption - the data does not state the cause).",
                f"Plan inventory, staffing and marketing ahead of {hi['Month name']}, and avoid reading the {lo['Month name']} dip as a problem without checking the usual pattern."))

    ins += _share_insight(df, "Category", "Category", currency)
    ins += _share_insight(df, "Region", "Region", currency)

    # products ---------------------------------------------------------------------------------------------
    if an.has(df, "Product") and df["Product"].nunique() >= 10:
        p = an.pareto(df, "Product")
        if p:
            ins.append(Insight(
                "Products", "Revenue concentration across products",
                f"The top 10% of products ({int(np.ceil(p['n_items'] * 0.1)):,}) generate {p['top10pct_share']:.0f}% of sales; {p['n_for_80']:,} products "
                f"({p['pct_items_for_80']:.0f}% of {p['n_items']:,}) account for 80% of sales.",
                "A strong concentration means a small group of products carries the business; a long tail of low sellers may add complexity and holding cost." if p["pct_items_for_80"] < 40 else "Sales are comparatively spread across the range.",
                "Prioritise availability for the top products (see ABC analysis in Demand Segmentation) and review slow-moving tail items."))
        g, basis = an.period_growth(df, "Product")
        if g is not None:
            steady = g[g["Previous active months"] >= 3]
            big = steady[steady["Previous"] >= steady["Previous"].quantile(0.75)] if len(steady) >= 8 else steady.iloc[0:0]
            dec = big[big["Growth %"] <= -20].sort_values("Growth %").head(3)
            if len(dec):
                names = "; ".join(f"{r['Product']} ({'no sales' if r['Current'] == 0 else format(r['Growth %'], '+.0f') + '%'})" for _, r in dec.iterrows())
                ins.append(Insight(
                    "Products", "Previously strong products are declining",
                    f"Among products that sold in 3+ months of the earlier period and were in its top quarter by sales, comparing the {basis}: {names}.",
                    "Declines may reflect lost distribution, substitution, price changes or normal fluctuation.",
                    "Review these products for stock-outs, pricing or competition before reducing support."))
        v = an.demand_variability(df, "Product")
        if v is not None and len(v) and v.iloc[0]["Demand CV"] >= 1.0:
            names = "; ".join(f"{r['Product']} (CV {r['Demand CV']:.1f})" for _, r in v.head(3).iterrows())
            ins.append(Insight(
                "Products", "Unusually variable demand",
                f"Products with the most erratic monthly sales (among those sold in 6+ months): {names}. A CV above 1 means monthly sales fluctuate by more than their average.",
                "Erratic demand is harder to forecast and often needs higher safety stock or make-to-order handling.",
                "Check whether the variability is driven by a few large orders or by seasonality before setting stock levels."))

    # customers --------------------------------------------------------------------------------------------
    cs = an.customer_stats(df)
    if cs and cs["n_customers"] >= 10:
        ins.append(Insight(
            "Customers", "Customer base and repeat purchasing",
            f"{cs['repeat_rate']:.0f}% of the {cs['n_customers']:,} customers bought more than once (based on {cs['frequency_basis']}); the top 10% of customers account for {cs['top10_share']:.0f}% of sales.",
            "A high top-decile share means revenue depends on a small group of customers; a low repeat rate points to acquisition-driven rather than loyalty-driven sales." if cs["top10_share"] >= 35 or cs["repeat_rate"] < 50 else "Revenue is reasonably distributed across a loyal customer base.",
            "Protect and grow the highest-value customers and use the segmentation page to find lapsed customers worth re-engaging."))

    # profit -----------------------------------------------------------------------------------------------
    if an.has(df, "Profit"):
        profit = float(df["Profit"].sum())
        margin = profit / total * 100 if total else np.nan
        ins.append(Insight("Profit", "Overall profitability",
                           f"Total profit was {fmt_money(profit, currency)} on sales of {fmt_money(total, currency)}, a margin of {margin:.1f}%.",
                           "Margin tells how much of each unit of sales is kept; compare it with your target or industry benchmarks.",
                           "Look at margin by category and product to see where it is earned or lost."))
        for col in ("Category", "Product"):
            pt = an.profit_by(df, col) if an.has(df, col) else None
            if pt is not None:
                neg = pt[pt["Profit"] < 0]
                if len(neg):
                    worst = neg.sort_values("Profit").head(3)
                    names = "; ".join(f"{r[col]} ({fmt_money(r['Profit'], currency)})" for _, r in worst.iterrows())
                    ins.append(Insight("Profit", f"Loss-making {col.lower()}s",
                                       f"{len(neg):,} {col.lower()}(s) have negative total profit. Largest losses: {names}.",
                                       "Losses can come from discounting, high costs or returns - the data shows the outcome, not the cause.",
                                       "Review pricing, discounts and costs for these items."))
                    break

    # forecast ---------------------------------------------------------------------------------------------
    if forecast is not None:
        ff, bt, hist = forecast
        h = ff.horizon
        fsum = float(ff.table["Forecast"].sum())
        recent = float(hist.iloc[-h:].sum())
        if recent > 0:
            ch = (fsum - recent) / recent * 100
            rel = f" The backtest reliability is {bt.reliability.lower()}." if bt is not None else ""
            ins.append(Insight(
                "Forecast", "What the forecast suggests",
                f"The {ff.model} model projects {fmt_money(fsum, currency)} over the next {h} period(s), {ch:+.1f}% versus the last {h} period(s) ({fmt_money(recent, currency)}).{rel}",
                "Forecasts extrapolate historical patterns; they cannot anticipate promotions, price changes or market shocks.",
                "Use the forecast range (not just the central value) for planning, and revisit it as new data arrives."))
    # anomalies --------------------------------------------------------------------------------------------
    if anomalies is not None and anomalies.n_anomalies:
        top = anomalies.anomalies.head(3)
        desc = "; ".join(f"{pd.Timestamp(r['Date']):%Y-%m-%d} ({r['Direction'].lower()}, {r['Deviation %']:+.0f}% vs expected)" if np.isfinite(r["Deviation %"]) else f"{pd.Timestamp(r['Date']):%Y-%m-%d}" for _, r in top.iterrows())
        ins.append(Insight(
            "Anomalies", "Periods worth investigating",
            f"{anomalies.n_anomalies} period(s) ({anomalies.pct:.1f}% of the series) deviated unusually from the expected level at {anomalies.sensitivity.lower()} sensitivity. Strongest: {desc}.",
            "Unusual periods may be caused by promotions, stock-outs, data-entry issues or one-off large orders - they are not automatically problems or errors.",
            "Check what happened in these periods (campaigns, supply issues, bulk orders) and decide whether they should be excluded from planning."))
    return ins
