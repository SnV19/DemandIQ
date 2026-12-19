"""Reusable Streamlit UI building blocks: styling, KPI cards, charts, sticky widgets and global filters."""
from __future__ import annotations

import html
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from . import state
from .pipeline import Dataset
from .utils import ASSETS, FREQ_LABELS

PALETTE = ["#3B82F6", "#14B8A6", "#F59E0B", "#A78BFA", "#F472B6", "#22C55E", "#38BDF8", "#FB923C"]
TEXT, MUTED, GRID = "#CBD5E1", "#94A3B8", "rgba(148,163,184,0.14)"


# ----------------------------------------------------------------------------- global styling
@lru_cache(maxsize=1)
def _css() -> str:
    return (ASSETS / "styles" / "main.css").read_text(encoding="utf-8")


def _register_plotly_template() -> None:
    if "demandiq" in pio.templates:
        return
    pio.templates["demandiq"] = go.layout.Template(layout=go.Layout(
        colorway=PALETTE, font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=TEXT, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)), margin=dict(l=10, r=10, t=44, b=10),
        hoverlabel=dict(bgcolor="#16223A", font=dict(color="#E2E8F0")), title=dict(font=dict(size=15, color="#E2E8F0"), x=0.0),
    ))
    pio.templates.default = "demandiq"


def setup() -> None:
    """Call once per run from the app entry point."""
    _register_plotly_template()
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- layout helpers
def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='diq-page-title'>{html.escape(title)}</div><div class='diq-page-sub'>{html.escape(subtitle)}</div>", unsafe_allow_html=True)


def section(title: str, desc: str = "") -> None:
    d = f"<p>{html.escape(desc)}</p>" if desc else ""
    st.markdown(f"<div class='diq-section'><h3>{html.escape(title)}</h3>{d}</div>", unsafe_allow_html=True)


def kpi_cards(items: list[dict]) -> None:
    cards = "".join(
        f"<div class='diq-kpi' title='{html.escape(str(i.get('help', '')))}'><div class='l'>{html.escape(str(i['label']))}</div>"
        f"<div class='v'>{html.escape(str(i['value']))}</div>" + (f"<div class='s'>{html.escape(str(i['sub']))}</div>" if i.get("sub") else "") + "</div>"
        for i in items)
    st.markdown(f"<div class='diq-kpis'>{cards}</div>", unsafe_allow_html=True)


def empty_state(title: str, text: str = "") -> None:
    st.markdown(f"<div class='diq-empty'><div class='h'>{html.escape(title)}</div>{html.escape(text)}</div>", unsafe_allow_html=True)


def banner(ds: Dataset, df: pd.DataFrame, filters_text: str) -> None:
    pill = "sample" if ds.source == "sample" else "upload"
    label = "Sample dataset" if ds.source == "sample" else "Uploaded dataset"
    flt = f" &nbsp;|&nbsp; Filters: <b>{html.escape(filters_text)}</b>" if filters_text else ""
    st.markdown(
        f"<div class='diq-banner'><span class='diq-pill {pill}'>{label}</span><b>{html.escape(ds.name)}</b>"
        f"<span>{len(df):,} of {ds.prepared.n_clean:,} rows &nbsp;|&nbsp; {df['Date'].min():%d %b %Y} - {df['Date'].max():%d %b %Y}{flt}</span></div>", unsafe_allow_html=True)


def plot(fig: go.Figure, key: str | None = None, height: int | None = 380) -> None:
    fig.update_layout(template="demandiq")
    if fig.layout.title and fig.layout.title.text:  # horizontal legends go below the plot when a title is shown
        leg = fig.layout.legend
        if leg and leg.orientation == "h" and (leg.y is None or leg.y >= 1):
            fig.update_layout(legend=dict(orientation="h", y=-0.14, yanchor="top", x=0))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def rnd(df: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """Round only the numeric columns (DataFrame.round warns about datetime columns)."""
    num = df.select_dtypes("number").columns
    return df.assign(**{c: df[c].round(n) for c in num})


def table(df: pd.DataFrame, height: int | None = None, **kw) -> None:
    """Full-width table; height follows the content (up to 440 px) unless given."""
    if height is None:
        height = int(min(38 + 35 * (len(df) + 1), 440))
    st.dataframe(df, width="stretch", hide_index=True, height=height, **kw)


def note(text: str) -> None:
    st.markdown(f"<div class='diq-note'>{html.escape(text)}</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- sticky widgets
def sticky(widget, label: str, key: str, default=None, options=None, **kw):
    """A widget whose value survives visiting pages that do not render it (Streamlit drops such widget state).

    State is kept under `s_<key>` and purged only when the active dataset changes.
    """
    wkey, skey = f"w_{key}", f"s_{key}"
    if wkey not in st.session_state:
        st.session_state[wkey] = st.session_state.get(skey, default)
    cur = st.session_state[wkey]
    if options is not None:
        opts = list(options)
        if isinstance(cur, (list, tuple)) and widget is st.multiselect:
            st.session_state[wkey] = [c for c in cur if c in opts]
        elif widget in (st.selectbox, st.radio, st.select_slider, st.segmented_control, st.pills) and cur not in opts:
            st.session_state[wkey] = default if default in opts else (opts[0] if opts else None)
    val = widget(label, options=options, key=wkey, **kw) if options is not None else widget(label, key=wkey, **kw)
    st.session_state[skey] = val
    return val


# ----------------------------------------------------------------------------- guards and filters
def require_dataset() -> Dataset:
    ds = state.get_dataset()
    if ds is None:
        page_header("No dataset selected", "Choose a dataset to unlock this page.")
        empty_state("Start with the sample dataset or upload your own sales data", "DemandIQ needs a dataset before it can show analytics.")
        c1, c2, _ = st.columns([1, 1, 3])
        if c1.button("Try the sample dataset", type="primary", width="stretch", key="req_sample"):
            with st.spinner("Loading sample dataset..."):
                state.activate("sample")
            st.rerun()
        if c2.button("Upload data", width="stretch", key="req_upload"):
            st.switch_page("pages/upload.py")
        st.stop()
    return ds


@dataclass
class Ctx:
    ds: Dataset
    df: pd.DataFrame          # filtered data
    freq: str
    filters_text: str
    filter_sig: str           # changes whenever the filtered data selection changes


_PLURALS = {"Category": "categories", "Region": "regions", "Product": "products", "Customer": "customers"}
FILTER_FIELDS = (("Category", "Category"), ("Region", "Region"), ("Product", "Product"), ("Customer", "Customer"))
MAX_OPTIONS = 1000


def sidebar_filters(ds: Dataset, with_freq: bool = True) -> Ctx:
    """Render the global filters in the sidebar and return the filtered data used by every page."""
    df = ds.clean
    sel_text: list[str] = []
    with st.sidebar:
        st.markdown("##### Filters")
        dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
        rng = sticky(st.date_input, "Date range", "date", default=(dmin, dmax), min_value=dmin, max_value=dmax)
        mask = pd.Series(True, index=df.index)
        if isinstance(rng, (tuple, list)) and len(rng) == 2 and (rng[0] > dmin or rng[1] < dmax):
            mask &= (df["Date"] >= pd.Timestamp(rng[0])) & (df["Date"] < pd.Timestamp(rng[1]) + pd.Timedelta(days=1))
            sel_text.append(f"{rng[0]:%d %b %Y} - {rng[1]:%d %b %Y}")
        for col, label in FILTER_FIELDS:
            if col not in df.columns or df[col].nunique() < 2:
                continue
            ranked = df.groupby(col)["Sales"].sum().sort_values(ascending=False)
            opts = ranked.index.tolist()[:MAX_OPTIONS]
            chosen = sticky(st.multiselect, label, f"f_{col}", default=[], options=opts, placeholder=f"All {_PLURALS.get(label, label.lower() + 's')}")
            if len(ranked) > MAX_OPTIONS:
                st.caption(f"Showing the top {MAX_OPTIONS:,} of {len(ranked):,} by sales.")
            if chosen:
                mask &= df[col].isin(chosen)
                sel_text.append(f"{label}: {', '.join(map(str, chosen[:3]))}{'...' if len(chosen) > 3 else ''}")
        freq = "M"
        if with_freq:
            freq = sticky(st.segmented_control, "Time granularity", "freq", default="M", options=["D", "W", "M"], format_func=lambda x: FREQ_LABELS[x]) or "M"
    out = df[mask]
    if out.empty:
        page_header("No data for the current filters", "")
        st.warning("No rows match the current filters. Widen the date range or clear some selections in the sidebar.")
        st.stop()
    text = "; ".join(sel_text)
    from .utils import stable_hash

    sig = stable_hash({"uid": ds.uid, "n": len(out), "min": str(out["Date"].min()), "max": str(out["Date"].max()), "sum": round(float(out["Sales"].sum()), 4), "f": text})
    return Ctx(ds, out, freq, text, sig)
