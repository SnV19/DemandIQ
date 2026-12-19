"""Sales forecasting with fair rolling-origin model comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demandiq import cached, ui
from demandiq.forecasting import CRITERIA, METRIC_NOTES, MODELS, prophet_available
from demandiq.reporting import to_csv_bytes, to_excel_bytes
from demandiq.utils import FREQ_LABELS, fmt_money, stable_hash

ds = ui.require_dataset()
ctx = ui.sidebar_filters(ds, with_freq=False)
df, cur = ctx.df, ds.currency
ui.page_header("Sales Forecasting", "Compare forecasting models fairly with rolling backtests, then forecast the future with the best one.")
ui.banner(ds, df, ctx.filters_text)

# ----------------------------------------------------------------------------- configuration
targets = ["Total sales"] + [c for c in ("Category", "Region", "Product") if c in df.columns and df[c].nunique() > 1]
with st.container(border=True):
    ui.section("Forecast setup")
    r1 = st.columns([1.2, 1.5, 1.5, 1])
    with r1[0]:
        target_type = ui.sticky(st.selectbox, "Forecast target", "fc_target", default="Total sales", options=targets,
                                help="Total sales is the most reliable. Group forecasts need enough regular sales history.")
    group_col = None if target_type == "Total sales" else target_type
    group_value = None
    with r1[1]:
        if group_col:
            ranked = df.groupby(group_col)["Sales"].sum().sort_values(ascending=False).index.tolist()[:300]
            group_value = ui.sticky(st.selectbox, f"{group_col}", f"fc_group_{group_col}", default=ranked[0], options=ranked)
        else:
            st.text_input("Selection", value="All sales (filtered)", disabled=True, key="fc_dummy")
    with r1[2]:
        freq = ui.sticky(st.segmented_control, "Frequency", "fc_freq", default="M", options=["D", "W", "M"], format_func=lambda x: FREQ_LABELS[x]) or "M"
    with r1[3]:
        default_h = {"M": 6, "W": 8, "D": 30}[freq]
        horizon = int(ui.sticky(st.number_input, f"Horizon ({FREQ_LABELS[freq].lower()[:-2] if freq != 'W' else 'week'}s ahead)", f"fc_h_{freq}", default=default_h, min_value=1, max_value=36 if freq != "D" else 90, step=1))
    r2 = st.columns([2, 1, 1, 1, 1])
    avail_models = [m for m in MODELS if m != "Prophet" or prophet_available()]
    with r2[0]:
        models = ui.sticky(st.multiselect, "Models", "fc_models", default=avail_models, options=avail_models,
                           help="Naive is always evaluated as the reference baseline.")
        if not prophet_available():
            st.caption("Prophet is optional and not installed - see the README to enable it.")
    with r2[1]:
        n_folds = int(ui.sticky(st.slider, "Backtest folds", "fc_folds", default=6, min_value=3, max_value=12, help="Number of historical forecast origins used to test every model."))
    with r2[2]:
        criterion = ui.sticky(st.selectbox, "Selection metric", "fc_crit", default="WAPE", options=CRITERIA, help=METRIC_NOTES.get("WAPE"))
    with r2[3]:
        fill = ui.sticky(st.selectbox, "Empty periods", "fc_fill", default="zero", options=["zero", "interpolate"], format_func=lambda x: {"zero": "Zero sales", "interpolate": "Interpolate"}[x],
                         help="How to treat periods that have no transactions at all. This is an assumption - choose what fits your business.")
    with r2[4]:
        level = float(ui.sticky(st.selectbox, "Interval", "fc_level", default=0.8, options=[0.8, 0.9, 0.95], format_func=lambda x: f"{int(x * 100)}%"))
    run = st.button("Run forecast", type="primary", key="fc_run")

cfg = dict(freq=freq, horizon=horizon, models=list(models), n_folds=n_folds, criterion=criterion, group_col=group_col, group_value=group_value, fill=fill, level=level)
sig = stable_hash({"filter": ctx.filter_sig, "cfg": cfg})

if run:
    with st.spinner("Backtesting models and fitting the forecast..."):
        bundle, err = cached.forecast(df, cfg)
    st.session_state["res_forecast"] = {"sig": sig, "bundle": bundle, "err": err, "cfg": cfg}

res = st.session_state.get("res_forecast")
if res is None:
    ui.empty_state("Ready when you are", "Choose the settings above and press Run forecast. Models are tested on past data before any forecast is shown.")
    st.stop()
if res["sig"] != sig:
    st.info("The filters or settings changed since the last run, so the previous results are hidden. Press **Run forecast** to update.", icon=":material/refresh:")
    st.stop()
if res["err"]:
    st.error(res["err"], icon=":material/error:")
    st.stop()

bundle = res["bundle"]
bt, y = bundle.bt, bundle.y

# ----------------------------------------------------------------------------- model used for the future forecast
pick = st.selectbox("Model used for the future forecast", ["Recommended (" + str(bt.recommended) + ")"] + [m for m in bt.models_run if m != bt.recommended], key="w_fc_pick_" + sig,
                    help="The recommended model is chosen from the backtest. You can override it to compare.")
model_used = bt.recommended if pick.startswith("Recommended") else pick
ff, err = cached.future(y, model_used, freq, horizon, level, bt, sig)
if err:
    st.error(err)
    st.stop()
tbl = ff.table
h = horizon
recent = float(y.iloc[-h:].sum()) if len(y) >= h else float("nan")
fsum = float(tbl["Forecast"].sum())
chg = (fsum - recent) / recent * 100 if recent else float("nan")
best_row = bt.metrics.set_index("Model").loc[model_used]

ui.kpi_cards([
    {"label": "Model used", "value": model_used, "sub": "recommended" if model_used == bt.recommended else "your override"},
    {"label": f"Backtest {bt.criterion}", "value": f"{best_row[bt.criterion]:.1f}" + ("" if bt.criterion in ("MAE", "RMSE") else "%"), "sub": "lower is better"},
    {"label": "Backtest reliability", "value": bt.reliability, "sub": f"{bt.n_folds} folds x {bt.horizon} steps"},
    {"label": f"Next {h} period(s)", "value": fmt_money(fsum, cur), "sub": f"{chg:+.1f}% vs last {h}" if np.isfinite(chg) else ""},
    {"label": "Next period", "value": fmt_money(float(tbl['Forecast'].iloc[0]), cur), "sub": f"{tbl['Date'].iloc[0]:%b %Y}" if freq == "M" else f"{tbl['Date'].iloc[0]:%d %b %Y}"},
])
if bt.reliability == "Baseline only":
    st.warning("Only the Naive baseline could be evaluated at this frequency - the history is too short for the other models. Try Weekly or Daily frequency for a real model comparison.", icon=":material/warning:")
elif bt.reliability == "Low":
    st.warning("Backtest evidence is weak (very few out-of-sample points). Treat all forecasts here as rough guidance only.", icon=":material/warning:")
for n in bundle.info.notes:
    st.caption(n)
for m, why in bt.excluded.items():
    st.caption(f"{m} was not evaluated: {why}")

tabs = st.tabs(["Forecast", "Model comparison", "Backtest details", "Methodology"])

# ----------------------------------------------------------------------------- tab 1
with tabs[0]:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y.index, y=y.values, name="Historical", mode="lines", line=dict(color=ui.PALETTE[0], width=2), hovertemplate="%{x|%d %b %Y}<br>" + cur + "%{y:,.0f}<extra>Historical</extra>"))
    fig.add_trace(go.Scatter(x=list(tbl["Date"]) + list(tbl["Date"])[::-1], y=list(tbl["Upper"]) + list(tbl["Lower"])[::-1], fill="toself", fillcolor="rgba(20,184,166,0.18)",
                             line=dict(width=0), name=f"{int(level * 100)}% interval", hoverinfo="skip"))
    join_x = [y.index[-1]] + list(tbl["Date"])
    join_y = [y.iloc[-1]] + list(tbl["Forecast"])
    fig.add_trace(go.Scatter(x=join_x, y=join_y, name=f"Forecast ({model_used})", mode="lines+markers", line=dict(color=ui.PALETTE[1], width=2.4, dash="dash"), marker=dict(size=6),
                             hovertemplate="%{x|%d %b %Y}<br>" + cur + "%{y:,.0f}<extra>Forecast</extra>"))
    fig.add_shape(type="line", x0=y.index[-1], x1=y.index[-1], y0=0, y1=1, yref="paper", line=dict(color=ui.MUTED, dash="dot", width=1))
    fig.add_annotation(x=y.index[-1], y=1, yref="paper", text="forecast starts", showarrow=False, xanchor="right", font=dict(color=ui.MUTED, size=11))
    fig.update_layout(title=f"{bundle.target_label} - history and forecast", legend=dict(orientation="h", y=1.12, x=0), yaxis_title=None)  # legend moved below by ui.plot
    ui.plot(fig, key="fc_chart", height=420)
    st.caption(ff.interval_method)
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        ui.section("Forecast table")
        show = tbl.copy()
        prev = np.concatenate([[y.iloc[-1]], tbl["Forecast"].to_numpy()[:-1]])
        show["Change vs previous %"] = (tbl["Forecast"].to_numpy() - prev) / np.where(prev != 0, prev, np.nan) * 100
        st.dataframe(ui.rnd(show, 1), width="stretch", hide_index=True, height=320,
                     column_config={"Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD")})
        d1, d2 = st.columns(2)
        d1.download_button("Download CSV", to_csv_bytes(tbl), "demandiq_forecast.csv", "text/csv", width="stretch", key="dl_fc_csv")
        d2.download_button("Download Excel", to_excel_bytes({"Forecast": tbl, "Model comparison": bt.metrics}), "demandiq_forecast.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", key="dl_fc_xlsx")
    with c2:
        ui.section("Forecast trend and growth")
        gg = show.copy()
        fig = go.Figure(go.Bar(x=gg["Date"], y=gg["Change vs previous %"], marker_color=np.where(gg["Change vs previous %"] >= 0, ui.PALETTE[1], "#EF4444"),
                               hovertemplate="%{x|%d %b %Y}<br>%{y:+.1f}%<extra></extra>"))
        fig.update_layout(yaxis_title="% vs previous period", xaxis_title=None)
        ui.plot(fig, key="fc_growth", height=260)
        st.markdown(f"Forecast total for the next **{h}** period(s): **{fmt_money(fsum, cur)}**"
                    + (f" ({chg:+.1f}% compared with the last {h} period(s): {fmt_money(recent, cur)})." if np.isfinite(chg) else "."))

# ----------------------------------------------------------------------------- tab 2
with tabs[1]:
    ui.section("Which model is best?", "All models were refit at the same historical origins and forecast the same unseen periods.")
    st.success(f"**Recommended: {bt.recommended}.** {bt.reason}", icon=":material/verified:")
    met = bt.metrics.sort_values("Rank").reset_index(drop=True)
    fmt = {c: "{:,.1f}" for c in ("MAE", "RMSE", "Bias")} | {c: "{:.1f}" for c in ("MAPE", "sMAPE", "WAPE")}
    st.dataframe(met.style.format(fmt, na_rep="n/a"), width="stretch", hide_index=True)
    fig = px.bar(met, x="Model", y=bt.criterion, text=met[bt.criterion].map(lambda v: f"{v:,.1f}"))
    fig.update_traces(marker_color=[ui.PALETTE[1] if m == bt.recommended else ui.PALETTE[0] for m in met["Model"]], textposition="outside")
    fig.update_layout(title=f"Backtest {bt.criterion} by model (lower is better)", xaxis_title=None, yaxis_title=bt.criterion)
    ui.plot(fig, key="fc_models", height=320)
    for n in bt.notes:
        st.caption(n)
    with st.expander("What do the metrics mean (and where do they mislead)?"):
        for k, v in METRIC_NOTES.items():
            st.markdown(f"- **{k}** - {v}")
        zero = int(bt.metrics["Zero actuals skipped (MAPE)"].max())
        if zero:
            st.markdown(f"- {zero} actual value(s) were zero and were skipped when computing MAPE.")
    st.download_button("Download model comparison (CSV)", to_csv_bytes(met), "demandiq_model_comparison.csv", "text/csv", key="dl_models")

# ----------------------------------------------------------------------------- tab 3
with tabs[2]:
    ui.section("Backtest forecasts vs actuals", "Each line is a model's forecast from one historical origin, shown against what actually happened.")
    pred = bt.predictions
    fold = st.slider("Fold (1 = oldest origin)", 1, bt.n_folds, bt.n_folds, key="fc_fold_view")
    pf = pred[pred["Fold"] == fold]
    fig = go.Figure()
    actual = pf[pf["Model"] == pf["Model"].iloc[0]]
    hist_ctx = y[y.index <= actual["Origin"].iloc[0]].iloc[-24:]
    fig.add_trace(go.Scatter(x=hist_ctx.index, y=hist_ctx.values, name="Training data (end)", line=dict(color=ui.MUTED, width=1.5)))
    fig.add_trace(go.Scatter(x=actual["Date"], y=actual["Actual"], name="Actual", mode="lines+markers", line=dict(color="#E2E8F0", width=2.4)))
    for i, m in enumerate(bt.models_run):
        pm = pf[pf["Model"] == m]
        fig.add_trace(go.Scatter(x=pm["Date"], y=pm["Forecast"], name=m, mode="lines+markers", line=dict(color=ui.PALETTE[i % len(ui.PALETTE)], dash="dash")))
    fig.update_layout(legend=dict(orientation="h", y=1.15, x=0))
    ui.plot(fig, key="fc_bt_view", height=360)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        ui.section("Error by forecast distance", "Average absolute error for 1, 2, 3... periods ahead.")
        fig = px.line(bt.by_step, x="Step", y="MAE", color="Model", markers=True)
        fig.update_layout(xaxis=dict(dtick=1))
        ui.plot(fig, key="fc_step", height=300)
    with c2:
        ui.section(f"{bt.criterion} by fold", "Shows whether a model's advantage is consistent or driven by one period.")
        fig = px.line(bt.by_fold, x="Fold", y=bt.criterion, color="Model", markers=True)
        fig.update_layout(xaxis=dict(dtick=1))
        ui.plot(fig, key="fc_fold", height=300)
    with st.expander("All backtest predictions"):
        ui.table(ui.rnd(pred, 2), height=320)
        st.download_button("Download backtest predictions (CSV)", to_csv_bytes(pred), "demandiq_backtest.csv", "text/csv", key="dl_bt")

# ----------------------------------------------------------------------------- tab 4
with tabs[3]:
    st.markdown(f"""
**Models.** *Naive* repeats the last value; *Seasonal Naive* repeats the last full season; *SARIMA* (1,1,1)(0,1,1,m) captures trend and seasonality
(seasonal part only when there is enough history); *XGBoost* learns from lagged sales, calendar features and a removed linear trend and forecasts step by step;
*Prophet* (optional) adds a decomposable trend/seasonality model. Model settings are fixed in advance - nothing is tuned on the test periods.

**Fair evaluation.** Using rolling-origin backtesting, each model is trained only on data before an origin, forecasts the next {bt.horizon} {FREQ_LABELS[freq].lower()} period(s)
*without seeing the actuals*, and is scored against what really happened. This is repeated for {bt.n_folds} origins. All models share exactly the same origins and test points,
and XGBoost feeds its own predictions back as inputs, so it never sees future actuals.

**Selection.** The model with the lowest {bt.criterion} across all backtest points is recommended. Because the same backtest is used to compare and choose between models,
the winner's error is slightly optimistic; with few folds the ranking can change when new data arrives.

**Future forecast.** The chosen model is refit on **all** history and forecasts {h} period(s) beyond the last observation.
{ff.interval_method}

**Limitations.** Forecasts assume future behaviour resembles the past. Promotions, price changes, stock-outs and market shocks are not modelled.
Incomplete first/last periods are excluded, and empty periods are handled as set in *Empty periods*.
""")
