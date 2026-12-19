# LEGACY BACKUP of the original DemandIQ v1 dashboard (internship version).
# Only the data paths were changed so it runs from the new folder layout; logic is untouched.
# Run with:  streamlit run app_legacy.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# LOAD DATA
# -----------------------------
sales_df = pd.read_csv("historical/data/processed/sales_cleaned.csv")
monthly_ts = pd.read_csv("historical/data/processed/monthly_time_series.csv")
comparison = pd.read_csv("historical/outputs/model_comparison.csv")
clusters = pd.read_csv("historical/outputs/product_clusters.csv")
iso = pd.read_csv("historical/outputs/isolation_forest_results.csv")

sales_df["Order Date"] = pd.to_datetime(sales_df["Order Date"])
monthly_ts["Order Date"] = pd.to_datetime(monthly_ts["Order Date"])

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Filters")

category = st.sidebar.multiselect(
    "Category",
    sorted(sales_df["Category"].unique()),
    default=sorted(sales_df["Category"].unique())
)

region = st.sidebar.multiselect(
    "Region",
    sorted(sales_df["Region"].unique()),
    default=sorted(sales_df["Region"].unique())
)

filtered = sales_df[
    (sales_df["Category"].isin(category)) &
    (sales_df["Region"].isin(region))
]

# -----------------------------
# TITLE
# -----------------------------
st.title("📈 Sales Forecasting & Demand Intelligence Dashboard")

st.markdown(
"""
Interactive dashboard developed for the internship project.

Models Used

- SARIMA
- Prophet
- XGBoost
- Isolation Forest
- KMeans Clustering
"""
)

# -----------------------------
# KPI
# -----------------------------
c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "Total Sales",
    f"${filtered['Sales'].sum():,.0f}"
)

c2.metric(
    "Orders",
    filtered["Order ID"].nunique()
)

c3.metric(
    "Customers",
    filtered["Customer ID"].nunique()
)

c4.metric(
    "Products",
    filtered["Product ID"].nunique()
)

# -----------------------------
# MONTHLY SALES
# -----------------------------
st.subheader("Monthly Sales Trend")

monthly = (
    filtered
    .groupby(pd.Grouper(key="Order Date",freq="MS"))["Sales"]
    .sum()
)

fig,ax = plt.subplots(figsize=(12,5))

ax.plot(monthly.index,monthly.values,linewidth=3)

ax.set_title("Monthly Sales")

st.pyplot(fig)

# -----------------------------
# CATEGORY SALES
# -----------------------------
st.subheader("Category Sales")

category_sales = (
    filtered
    .groupby("Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

fig,ax = plt.subplots(figsize=(8,4))

sns.barplot(
    x=category_sales.index,
    y=category_sales.values,
    ax=ax
)

st.pyplot(fig)

# -----------------------------
# REGION SALES
# -----------------------------
st.subheader("Region Sales")

region_sales = (
    filtered
    .groupby("Region")["Sales"]
    .sum()
)

fig,ax = plt.subplots(figsize=(8,4))

sns.barplot(
    x=region_sales.index,
    y=region_sales.values,
    ax=ax
)

st.pyplot(fig)

# -----------------------------
# MODEL COMPARISON
# -----------------------------
st.subheader("Forecasting Model Comparison")

st.dataframe(comparison)

fig,ax = plt.subplots(figsize=(8,5))

comparison.set_index("Model").plot(
    kind="bar",
    ax=ax
)

st.pyplot(fig)

# -----------------------------
# ANOMALIES
# -----------------------------
st.subheader("Isolation Forest Results")

st.dataframe(iso.tail(10))

# -----------------------------
# CLUSTERS
# -----------------------------
st.subheader("Demand Segmentation")

st.dataframe(clusters.head(20))

# -----------------------------
# FOOTER
# -----------------------------
st.success("Dashboard Generated Successfully")