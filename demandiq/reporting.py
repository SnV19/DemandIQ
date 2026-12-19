"""Downloadable exports: CSV / Excel for tables and a PDF analysis report (reportlab + matplotlib, local only)."""
from __future__ import annotations

import io
import re
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import analytics as an  # noqa: E402
from .utils import fmt_money  # noqa: E402

ACCENT, ACCENT2, GREY, RED = "#2563EB", "#14B8A6", "#64748B", "#DC2626"


# ----------------------------------------------------------------------------- tabular exports
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def _sheet_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[\[\]\*\?/\\:]", "", name)[:31] or "Sheet"
    cand, i = base, 1
    while cand in used:
        i += 1
        cand = f"{base[:28]}_{i}"
    used.add(cand)
    return cand


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Write several DataFrames to one workbook (xlsx). Datetimes are written as dates."""
    buf = io.BytesIO()
    used: set[str] = set()
    with pd.ExcelWriter(buf, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as xw:
        for name, df in sheets.items():
            if df is None:
                continue
            d = df.copy()
            for c in d.columns:
                if isinstance(d[c].dtype, pd.DatetimeTZDtype):
                    d[c] = d[c].dt.tz_localize(None)
            d = d.head(1_000_000)
            sn = _sheet_name(name, used)
            d.to_excel(xw, sheet_name=sn, index=False)
            ws, wb = xw.sheets[sn], xw.book
            head = wb.add_format({"bold": True, "bg_color": "#E8EEF9", "border": 1})
            for i, c in enumerate(d.columns):
                ws.write(0, i, str(c), head)
                sample = d[c].head(200).astype(str)
                width = min(max(len(str(c)), int(sample.str.len().max()) if len(sample) else 8) + 2, 45)
                ws.set_column(i, i, width)
            ws.freeze_panes(1, 0)
    return buf.getvalue()


# ----------------------------------------------------------------------------- PDF helpers
def _pdf_text(s) -> str:
    s = str(s).replace("₹", "Rs ").replace("≥", ">=").replace("≤", "<=").replace("→", "->").replace("–", "-").replace("—", "-")
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return s.encode("cp1252", errors="replace").decode("cp1252")


def _fig_png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(labelsize=8)


def _chart_trend(s: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(s.index, s.values, color=ACCENT, lw=1.6)
    ax.fill_between(s.index, s.values, alpha=0.08, color=ACCENT)
    ax.set_title(title, fontsize=10, loc="left")
    _style(ax)
    return _fig_png(fig)


def _chart_bar(df: pd.DataFrame, col: str, title: str, n: int = 8):
    d = df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(d) + 1.0))
    ax.barh(d[col].astype(str).str.slice(0, 40), d["Sales"], color=ACCENT)
    ax.set_title(title, fontsize=10, loc="left")
    _style(ax)
    return _fig_png(fig)


def _chart_forecast(bundle):
    y, ff = bundle.y, bundle.ff.table
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(y.index, y.values, color=ACCENT, lw=1.6, label="Historical")
    ax.plot(ff["Date"], ff["Forecast"], color=ACCENT2, lw=1.8, marker="o", ms=3, label=f"Forecast ({bundle.ff.model})")
    ax.fill_between(ff["Date"], ff["Lower"], ff["Upper"], color=ACCENT2, alpha=0.2, label=f"{int(bundle.ff.level * 100)}% interval")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"Forecast - {bundle.target_label}", fontsize=10, loc="left")
    _style(ax)
    return _fig_png(fig)


def _chart_anomaly(res):
    f = res.frame
    fig, ax = plt.subplots(figsize=(7, 2.9))
    ax.plot(f["Date"], f["Actual"], color=ACCENT, lw=1.4, label="Actual")
    ax.plot(f["Date"], f["Expected"], color=GREY, lw=1, ls="--", label="Expected")
    a = f[f["Is Anomaly"]]
    ax.scatter(a["Date"], a["Actual"], color=RED, s=28, zorder=3, label="Anomaly")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Sales with detected anomalies", fontsize=10, loc="left")
    _style(ax)
    return _fig_png(fig)


def _chart_segments(seg):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, (name, g) in enumerate(seg.pca_points.groupby("Segment")):
        ax.scatter(g["PC1"], g["PC2"], s=8, alpha=0.6, label=name)
    ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel(f"PC1 ({seg.pca_var[0] * 100:.0f}%)", fontsize=8)
    ax.set_ylabel(f"PC2 ({seg.pca_var[1] * 100:.0f}%)", fontsize=8)
    ax.set_title(f"{seg.entity} segments (PCA view)", fontsize=10, loc="left")
    _style(ax)
    return _fig_png(fig)


def _table(df: pd.DataFrame, styles, max_rows: int = 15, col_widths=None, fmt=None):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle

    d = df.head(max_rows)
    cell = styles["Small"]
    rows = [[Paragraph(f"<b>{escape(_pdf_text(c))}</b>", cell) for c in d.columns]]
    for _, r in d.iterrows():
        vals = []
        for c in d.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                v = f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}"
            elif isinstance(v, pd.Timestamp):
                v = f"{v:%Y-%m-%d}"
            vals.append(Paragraph(escape(_pdf_text(v)), cell))
        rows.append(vals)
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF9")), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


# ----------------------------------------------------------------------------- PDF report
def build_pdf_report(ds, df: pd.DataFrame, freq: str, filters_text: str, forecast=None, anomalies=None, segments: dict | None = None,
                     insights: list | None = None, forecast_error: str | None = None, anomaly_error: str | None = None) -> bytes:
    """Create the analysis report for the CURRENT dataset and filters only (no static results)."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    cur = ds.currency
    ss = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("T", parent=ss["Title"], fontSize=24, textColor=colors.HexColor("#0F172A"), alignment=0, spaceAfter=4),
        "Sub": ParagraphStyle("S", parent=ss["Normal"], fontSize=11, textColor=colors.HexColor("#475569"), spaceAfter=10),
        "H1": ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor("#1D4ED8"), spaceBefore=10, spaceAfter=6),
        "H2": ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0F172A"), spaceBefore=6, spaceAfter=3),
        "Body": ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13),
        "Small": ParagraphStyle("Sm", parent=ss["BodyText"], fontSize=7.5, leading=9.5),
        "Note": ParagraphStyle("N", parent=ss["BodyText"], fontSize=8.5, leading=11, textColor=colors.HexColor("#475569")),
    }
    P = lambda t, s="Body": Paragraph(_pdf_text(escape(str(t))), styles[s])  # noqa: E731
    Pr = lambda t, s="Body": Paragraph(_pdf_text(t), styles[s])  # noqa: E731  (trusted markup)
    W = 17 * cm
    story = []

    def img(buf, width=W):
        im = Image(buf)
        ratio = im.imageHeight / im.imageWidth
        im.drawWidth, im.drawHeight = width, width * ratio
        return im

    # 1 dataset overview --------------------------------------------------------------------------------------
    story += [P("DemandIQ Analysis Report", "Title"), P("Turn Sales Data Into Smarter Decisions.", "Sub")]
    q = ds.quality
    story += [P("1. Dataset overview", "H1"),
              P(f"Dataset: {ds.name}  |  Generated: {datetime.now():%Y-%m-%d %H:%M}"),
              P(f"Period: {df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d}  |  Rows analysed: {len(df):,} (of {ds.prepared.n_raw:,} uploaded)"),
              P(f"Active filters: {filters_text or 'none'}"), P(f"Analysis frequency: {freq_name(freq)}")]
    mapped = ", ".join(f"{k}: {v}" for k, v in ds.mapping.items() if v)
    story += [Spacer(1, 4), P(f"Column mapping used - {mapped}", "Note")]

    # 2 data quality ------------------------------------------------------------------------------------------
    story += [P("2. Data quality summary", "H1"),
              P(f"Original rows: {ds.prepared.n_raw:,}; processed rows: {ds.prepared.n_clean:,}; removed: {len(ds.removed):,}.")]
    for line in ds.prepared.log:
        story.append(P("- " + line))
    for issue in q.issues:
        story.append(P(f"- [{issue['severity']}] {issue['message']}", "Note"))
    story.append(P(f"- {ds.prepared.date_note}", "Note"))

    # 3 KPIs ---------------------------------------------------------------------------------------------------
    story.append(P("3. Key performance indicators", "H1"))
    k = an.kpis(df, cur)
    story.append(_table(pd.DataFrame({"KPI": [x["label"] for x in k], "Value": [x["value"] for x in k]}), styles, col_widths=[6 * cm, 6 * cm]))

    # 4 analytics -----------------------------------------------------------------------------------------------
    story.append(P("4. Sales analytics", "H1"))
    s, _ = an.sales_series(df, freq)
    story.append(img(_chart_trend(s, f"{freq_name(freq)} sales")))
    for col, title in (("Category", "Sales by category"), ("Region", "Sales by region"), ("Product", "Top products by sales")):
        if an.has(df, col):
            story.append(img(_chart_bar(an.contribution(df, col), col, title), 14 * cm))

    # 5/6 forecasting ----------------------------------------------------------------------------------------------
    story += [PageBreak(), P("5. Forecasting methodology and results", "H1")]
    if forecast is not None:
        bt, ff = forecast.bt, forecast.ff
        story += [P(f"Target: {forecast.target_label}. Frequency: {freq_name(forecast.config['freq'])}. Horizon: {ff.horizon} period(s). Selected model: {ff.model}."),
                  P("Method: every model is refit at several historical forecast origins (rolling-origin backtesting) and forecasts the horizon without seeing the actual values; "
                    "all models share the same origins and test points. The selected model is then refit on all history to forecast the future.", "Note"),
                  img(_chart_forecast(forecast)), P("Forecast values", "H2"),
                  _table(ff.table.assign(Date=ff.table["Date"].dt.strftime("%Y-%m-%d")), styles, 24, [4 * cm, 4 * cm, 4 * cm, 4 * cm]),
                  P(ff.interval_method, "Note"),
                  P("6. Model comparison", "H1"),
                  _table(bt.metrics.drop(columns=["Zero actuals skipped (MAPE)"], errors="ignore").sort_values("Rank"), styles, 8),
                  Spacer(1, 4), P(f"Recommended: {bt.recommended}. {bt.reason}"), P(f"Backtest reliability: {bt.reliability}.", "Note")]
        for n in bt.notes + forecast.info.notes:
            story.append(P("- " + n, "Note"))
        for m, why in bt.excluded.items():
            story.append(P(f"- {m} was not evaluated: {why}", "Note"))
    else:
        story += [P(forecast_error or "A forecast was not generated for this report."), P("6. Model comparison", "H1"), P("Not available.")]

    # 7 anomalies ---------------------------------------------------------------------------------------------------
    story.append(P("7. Anomaly detection summary", "H1"))
    if anomalies is not None:
        story += [P(f"{anomalies.n_anomalies} anomalous period(s) ({anomalies.pct:.1f}%) at {anomalies.sensitivity.lower()} sensitivity. Expected level: {anomalies.baseline_kind}."),
                  img(_chart_anomaly(anomalies))]
        if anomalies.n_anomalies:
            t = anomalies.anomalies[["Date", "Actual", "Expected", "Deviation %", "Direction", "Methods"]].head(12)
            story.append(_table(t, styles, 12, [2.4 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 2 * cm, 5.6 * cm]))
        story.append(P("An anomaly is an unusual observation, not automatically an error or a business problem.", "Note"))
    else:
        story.append(P(anomaly_error or "Anomaly detection was not run for this report."))

    # 8 segmentation ---------------------------------------------------------------------------------------------------
    story.append(P("8. Segmentation findings", "H1"))
    shown = False
    for ent, seg in (segments or {}).items():
        if seg is None:
            continue
        shown = True
        story += [P(f"{ent} segments (k = {seg.best_k if False else len(seg.profile)})", "H2"), img(_chart_segments(seg), 11 * cm),
                  _table(seg.profile[[c for c in seg.profile.columns if c in ("Segment", "Members", "Share of members %", "Share of sales %")]], styles, 10, [6 * cm, 3 * cm, 4 * cm, 4 * cm])]
        for n in seg.notes[-3:]:
            story.append(P("- " + n, "Note"))
    if not shown:
        story.append(P("Segmentation was not available for this dataset (insufficient data or missing product/customer columns)."))

    # 9 insights -------------------------------------------------------------------------------------------------------
    story.append(P("9. Business insights", "H1"))
    for ins in insights or []:
        story += [P(f"{ins.topic}: {ins.title}", "H2"), Pr(f"<b>Observed:</b> {escape(ins.fact)}"), Pr(f"<b>Possible interpretation:</b> {escape(ins.interpretation)}"),
                  Pr(f"<b>Suggested action:</b> {escape(ins.action)}"), Spacer(1, 3)]
    if not insights:
        story.append(P("No insights were generated for the current selection."))

    # 10 limitations ----------------------------------------------------------------------------------------------------
    story += [P("10. Limitations and assumptions", "H1")]
    for line in [
        "All results are calculated from the uploaded data and the filters/settings shown above; nothing is carried over from other datasets.",
        "Forecasts extrapolate past patterns and do not know about future promotions, prices or events; prediction intervals are approximate.",
        "Backtest results rest on a limited number of historical windows; with short histories model rankings may change with new data.",
        "Periods with no transactions are treated as zero sales unless interpolation was selected; incomplete first/last periods are excluded from time-series models.",
        "Anomalies and segments are statistical groupings to guide investigation, not proof of errors or causes. Segment names are derived from cluster statistics.",
        "Insights are rule-based observations; interpretations are hypotheses to verify with business knowledge.",
    ]:
        story.append(P("- " + line))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(2 * cm, 1.2 * cm, "DemandIQ - generated locally from the active dataset")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                      title="DemandIQ Analysis Report", author="DemandIQ").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def freq_name(freq: str) -> str:
    return {"D": "Daily", "W": "Weekly", "M": "Monthly"}[freq]
