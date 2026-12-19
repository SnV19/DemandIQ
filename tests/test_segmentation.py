import numpy as np
import pandas as pd
import pytest

from demandiq.segmentation import MIN_ENTITIES, SegmentationError, abc_xyz, segment
from conftest import build


def make_customers(seed=0):
    """Three clearly different customer groups over 24 months."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp("2023-12-28")
    rows = []
    def add(cid, n, lo, hi, last_days_back, span_days):
        for _ in range(n):
            d = end - pd.Timedelta(days=int(rng.integers(last_days_back, last_days_back + span_days)))
            rows.append((d, f"C{cid}", f"O{len(rows)}", float(rng.uniform(lo, hi))))
    for i in range(25):
        add(f"W{i}", 40, 400, 900, 0, 120)           # whales: frequent, big, recent
    for i in range(60):
        add(f"R{i}", 6, 40, 120, 20, 500)            # regulars
    for i in range(40):
        add(f"L{i}", 2, 30, 90, 400, 200)            # lapsed: stopped buying long ago
    df = pd.DataFrame(rows, columns=["Date", "Customer", "OrderID", "Sales"])
    df["Product"] = "P" + (df.index % 30).astype(str)
    return df


@pytest.fixture(scope="module")
def customers():
    return segment(make_customers(), "Customer")


def test_clustering_runs_and_result_is_well_formed(customers):
    r = customers
    assert 2 <= r.best_k <= 8 and r.k_scores["Silhouette"].between(-1, 1).all()
    assert r.assignments["Segment"].notna().all() and len(r.assignments) == 125
    assert 0 < r.pca_var[0] + r.pca_var[1] <= 1.0 and {"PC1", "PC2", "Segment"} <= set(r.pca_points.columns)
    assert r.rfm and {"Recency (days)", "Frequency", "Monetary"} <= set(r.used_features) | set(r.features_raw.columns)


def test_labels_reflect_actual_cluster_statistics(customers):
    a = customers.assignments
    med = a.groupby("Segment")[["Monetary", "Recency (days)", "Frequency"]].median()
    assert "High-Value Customers" in med.index
    assert med["Monetary"].idxmax() == "High-Value Customers"              # high-value really has the top spend
    lapsed = [s for s in med.index if s.startswith("Lapsed")]
    assert lapsed and med.loc[lapsed[0], "Recency (days)"] == med["Recency (days)"].max()   # lapsed really is least recent
    assert a.loc[a.index.str.startswith("CW"), "Segment"].eq("High-Value Customers").mean() > 0.9   # whales land in high-value
    assert a.loc[a.index.str.startswith("CL"), "Segment"].str.startswith(("Lapsed", "Low")).mean() > 0.9


def test_segment_names_are_unique_and_profile_shares_sum_to_100(customers):
    p = customers.profile
    assert p["Segment"].is_unique and p["Share of members %"].sum() == pytest.approx(100.0) and p["Share of sales %"].sum() == pytest.approx(100.0)
    assert set(customers.explanations) == set(p["Segment"])


def test_k_override_is_respected():
    r = segment(make_customers(), "Customer", k=3)
    assert r.best_k == 3 and r.assignments["Cluster"].nunique() == 3 and any("you selected" in n or "Selected k = 3" in n for n in r.notes)


def test_product_segmentation_on_sample(sample_ds):
    r = segment(sample_ds.clean, "Product")
    a = r.assignments
    top = a.groupby("Segment")["Total Sales"].median().idxmax()
    assert top.startswith("High-Demand") and r.k_scores["Silhouette"].max() == pytest.approx(r.k_scores.set_index("k").loc[r.best_k, "Silhouette"], abs=0.021)
    assert "Total Sales" in r.used_features and "shipping" not in " ".join(r.used_features).lower()


def test_segmentation_is_deterministic(sample_ds):
    a = segment(sample_ds.clean, "Customer").assignments["Segment"]
    b = segment(sample_ds.clean, "Customer").assignments["Segment"]
    assert a.equals(b)


def test_missing_column_or_too_few_entities_raise_clear_errors():
    df = make_customers().drop(columns=["Customer"])
    with pytest.raises(SegmentationError, match="no Customer column"):
        segment(df, "Customer")
    few = make_customers()
    few = few[few["Customer"].isin(few["Customer"].unique()[: MIN_ENTITIES - 1])]
    with pytest.raises(SegmentationError, match="at least"):
        segment(few, "Customer")


def test_dataset_without_customer_column_has_no_customer_segmentation():
    ds = build("daily_store_profit.csv")
    assert "Customer" not in ds.clean.columns
    with pytest.raises(SegmentationError):
        segment(ds.clean, "Customer")


def test_abc_xyz(sample_ds):
    table, notes = abc_xyz(sample_ds.clean, "Product")
    assert table["Share %"].sum() == pytest.approx(100.0) and set(table["ABC"]) == {"A", "B", "C"} and notes
    assert table[table["ABC"] == "A"]["Share %"].sum() <= 80 + table["Share %"].max()
    assert table["Total Sales"].is_monotonic_decreasing and table["XYZ"].isin(["X", "Y", "Z", "n/a"]).all()


def test_abc_xyz_needs_12_months():
    df = build("short_history.csv").clean.assign(Product="A")
    with pytest.raises(SegmentationError, match="12 months"):
        abc_xyz(df, "Product")
