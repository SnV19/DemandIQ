"""Demand segmentation (KMeans + PCA) and ABC/XYZ classification."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from demandiq import cached, ui
from demandiq.reporting import to_csv_bytes, to_excel_bytes
from demandiq.segmentation import FEATURE_HELP, MIN_ENTITIES

ds = ui.require_dataset()
ctx = ui.sidebar_filters(ds, with_freq=False)
df, cur = ctx.df, ds.currency
ui.page_header("Demand Segmentation", "Group products or customers by how they actually behave - value, frequency, recency, variability and growth.")
ui.banner(ds, df, ctx.filters_text)

entities = [e for e in ("Product", "Customer") if e in df.columns and df[e].nunique() >= MIN_ENTITIES]
if not entities:
    ui.empty_state("Segmentation is not available for this selection",
                   f"It needs a product or customer column with at least {MIN_ENTITIES} distinct values in the current filter. Map those columns on the upload page or widen the filters.")
    st.stop()

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        entity = ui.sticky(st.selectbox, "Segment by", "sg_entity", default=entities[0], options=entities)
    with c2:
        k_choice = ui.sticky(st.selectbox, "Number of segments", "sg_k", default="Auto", options=["Auto"] + list(range(2, 9)), help="Auto uses silhouette analysis.")
    with c3:
        st.caption("Customers are segmented with RFM-style features (recency, frequency, monetary value, order value). Products use sales volume, order count, order value, "
                   "recency, demand variability and growth - only features the dataset supports are used.")

seg, err = cached.segmentation(df, entity, None if k_choice == "Auto" else int(k_choice))
if err:
    st.error(err, icon=":material/error:")
    st.stop()
st.session_state[f"res_seg_{entity}"] = {"sig": ctx.filter_sig, "res": seg}

tab_seg, tab_abc, tab_method = st.tabs(["Segments", "ABC / XYZ analysis", "Method"])

with tab_seg:
    sil = float(seg.k_scores.set_index("k").loc[seg.best_k, "Silhouette"])
    ui.kpi_cards([
        {"label": f"{entity}s analysed", "value": f"{len(seg.features_raw):,}"},
        {"label": "Segments", "value": f"{seg.best_k}", "sub": "chosen by silhouette" if k_choice == "Auto" else "set by you"},
        {"label": "Silhouette score", "value": f"{sil:.2f}", "sub": "-1 to 1, higher = better separated"},
        {"label": "Features used", "value": f"{len(seg.used_features)}", "sub": "listed in the Method tab", "help": ", ".join(seg.used_features)},
    ])
    prof = seg.profile
    seg_colors = {name: ui.PALETTE[i % len(ui.PALETTE)] for i, name in enumerate(prof["Segment"])}
    cols = st.columns(len(prof))
    for col, (_, r) in zip(cols, prof.iterrows()):
        sales_share = f"{r['Share of sales %']:.0f}% of sales" if "Share of sales %" in r else ""
        col.markdown(f"<div class='diq-kpi'><div class='l'>{r['Segment']}</div><div class='v'>{int(r['Members']):,}</div><div class='s'>{r['Share of members %']:.0f}% of {entity.lower()}s · {sales_share}</div></div>", unsafe_allow_html=True)

    a, b = st.columns([1.3, 1], gap="large")
    with a:
        ui.section("Segment map (PCA view)", f"2D projection of the clustering space (PC1 {seg.pca_var[0] * 100:.0f}% + PC2 {seg.pca_var[1] * 100:.0f}% of variance). Clusters are computed on all features, not on this projection.")
        fig = px.scatter(seg.pca_points, x="PC1", y="PC2", color="Segment", hover_name=entity, opacity=0.7, color_discrete_map=seg_colors)
        fig.update_traces(marker=dict(size=6))
        fig.update_layout(legend=dict(orientation="h", y=-0.18), xaxis_title="PC1", yaxis_title="PC2")
        ui.plot(fig, key="sg_pca", height=400)
    with b:
        ui.section("Distribution of segments", "Share of members vs share of sales.")
        long = prof.melt(id_vars="Segment", value_vars=[c for c in ("Share of members %", "Share of sales %") if c in prof.columns], var_name="Measure", value_name="%")
        fig = px.bar(long, x="Segment", y="%", color="Measure", barmode="group", color_discrete_sequence=[ui.PALETTE[3], ui.PALETTE[0]])
        fig.update_layout(xaxis_title=None, legend=dict(orientation="h", y=-0.25), yaxis_title="%")
        ui.plot(fig, key="sg_dist", height=400)

    ui.section("Cluster comparison", "Median of each feature per segment relative to the overall median (100 = typical).")
    raw = seg.assignments
    rows = []
    for f in seg.used_features:
        base = raw[f].median()
        if abs(base) < 1e-9:
            continue
        for sname, g in raw.groupby("Segment"):
            rows.append({"Feature": f, "Segment": sname, "Index": g[f].median() / base * 100})
    if rows:
        cmp_df = pd.DataFrame(rows)
        fig = px.bar(cmp_df, x="Feature", y="Index", color="Segment", barmode="group", color_discrete_map=seg_colors)
        fig.add_hline(y=100, line_dash="dot", line_color=ui.MUTED)
        fig.update_layout(xaxis_title=None, yaxis_title="Index (overall median = 100)", legend=dict(orientation="h", y=-0.25))
        ui.plot(fig, key="sg_cmp", height=360)

    ui.section("Segment profiles", "Names come from the cluster statistics (e.g. highest value, longest time since purchase) - they are not fixed in advance.")
    for name, text in seg.explanations.items():
        st.markdown(f"- **{text.split(' - ')[0]}** - {text.split(' - ', 1)[1]}")
    st.dataframe(prof.style.format({c: "{:,.1f}" for c in prof.columns if c not in ("Segment", "Members")}), width="stretch", hide_index=True)
    with st.expander("Feature definitions"):
        for f in seg.used_features:
            st.markdown(f"- **{f}** - {FEATURE_HELP.get(f, '')}")

    ui.section(f"{entity} assignments")
    out = seg.assignments.reset_index().rename(columns={"index": entity})
    q = st.text_input(f"Search {entity.lower()}", key="sg_search", placeholder="type to filter...")
    shown = out[out[entity].astype(str).str.contains(q, case=False, regex=False)] if q else out
    ui.table(ui.rnd(shown, 2), height=320)
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("Download CSV", to_csv_bytes(out), f"demandiq_{entity.lower()}_segments.csv", "text/csv", width="stretch", key="dl_sg_csv")
    d2.download_button("Download Excel", to_excel_bytes({"Assignments": out, "Segment profiles": prof, "Silhouette": seg.k_scores}), f"demandiq_{entity.lower()}_segments.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch", key="dl_sg_xlsx")

with tab_abc:
    ui.section(f"ABC / XYZ analysis ({entity.lower()}s)", "ABC ranks items by sales value; XYZ by how stable their monthly demand is. Needs at least 12 months of history.")
    res, err2 = cached.abc(df, entity)
    if err2:
        ui.empty_state("ABC/XYZ is not available", err2)
    else:
        table, notes = res
        cls = table[table["XYZ"] != "n/a"]
        mat = cls.groupby(["ABC", "XYZ"]).size().unstack(fill_value=0).reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
        share = cls.groupby(["ABC", "XYZ"])["Share %"].sum().unstack(fill_value=0).reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
        a, b = st.columns(2, gap="large")
        with a:
            fig = px.imshow(mat, text_auto=True, color_continuous_scale=["#16223A", "#3B82F6"], labels=dict(x="XYZ (variability)", y="ABC (value)", color=f"{entity}s"))
            fig.update_layout(title=f"Number of {entity.lower()}s")
            ui.plot(fig, key="abc_n", height=300)
        with b:
            fig = px.imshow(share.round(1), text_auto=True, color_continuous_scale=["#16223A", "#14B8A6"], labels=dict(x="XYZ (variability)", y="ABC (value)", color="% of sales"))
            fig.update_layout(title="Share of total sales (%)")
            ui.plot(fig, key="abc_s", height=300)
        for n in notes:
            st.caption(n)
        st.markdown("**Reading the grid:** AX = high-value, stable demand (plan tightly); AZ = high-value but erratic (hold safety stock, watch closely); CZ = low-value, erratic (candidates for review).")
        shown = ui.rnd(table.reset_index().rename(columns={"index": entity}), 2)
        ui.table(shown.head(500), height=320)
        st.download_button("Download ABC/XYZ (CSV)", to_csv_bytes(shown), f"demandiq_abc_xyz_{entity.lower()}.csv", "text/csv", key="dl_abc")

with tab_method:
    st.markdown(f"""
**Features.** Built per {entity.lower()} from the filtered data. Features that are mostly missing, constant, or almost identical to another feature (correlation above 0.95) are dropped.
Heavily skewed features are log-transformed and everything is standardised before clustering.

**Choosing k.** KMeans (10 restarts, fixed random seed) is run for k = 2 to 8 (as many as the data allows). The k with the highest **silhouette score** is selected;
because k = 2 often wins narrowly but is rarely useful, k = 3 is preferred when its score is within 0.02. You can override k above.

**PCA.** Used only to *draw* the clusters in two dimensions; the clustering itself uses every feature.

**Labels.** Each segment is named from its own statistics: for customers the combination of monetary value, frequency and recency (High-Value, Regular, Low-Engagement, Lapsed/At-Risk);
for products the volume, demand variability and growth (High-Demand, Volatile-Demand, Growing/Declining, Steady Mid-Volume, Low-Demand). A label is only used when the data supports it.

**Cautions.** Silhouette scores for real sales data are often low (0.2-0.4): segments overlap and should be treated as a practical grouping, not hard boundaries.
""")
    for n in seg.notes:
        st.markdown(f"- {n}")
    fig = px.line(seg.k_scores, x="k", y="Silhouette", markers=True)
    fig.add_vline(x=seg.best_k, line_dash="dot", line_color=ui.PALETTE[1])
    fig.update_layout(title="Silhouette score by number of clusters", xaxis=dict(dtick=1))
    ui.plot(fig, key="sg_sil", height=280)
