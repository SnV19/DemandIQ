"""Demand segmentation: feature engineering, KMeans with silhouette-based k, PCA view and data-driven labels."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .preprocessing import aggregate_series

MIN_ENTITIES = 15
MAX_K = 8


class SegmentationError(Exception):
    pass


FEATURE_HELP = {
    "Total Sales": "Sum of sales", "Quantity": "Total units", "Orders": "Distinct orders (or rows if no order id)",
    "Avg Order Value": "Sales per order", "Demand CV": "Variability of monthly sales (std / mean) - higher = less predictable",
    "Growth %": "Sales in the most recent third of the period vs the first third",
    "Active Share %": "Share of months with at least one sale", "Recency (days)": "Days since last purchase (lower = more recent)",
    "Frequency": "Number of orders", "Monetary": "Total spend",
}


@dataclass
class SegmentationResult:
    entity: str
    features_raw: pd.DataFrame
    used_features: list[str]
    dropped: dict[str, str]
    k_scores: pd.DataFrame
    best_k: int
    assignments: pd.DataFrame       # entity, Cluster, Segment + raw features
    profile: pd.DataFrame           # per segment summary
    explanations: dict[str, str]
    pca_points: pd.DataFrame
    pca_var: tuple[float, float]
    notes: list[str] = field(default_factory=list)
    rfm: bool = False


# ----------------------------------------------------------------------------- features
def _monthly_matrix(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df[["Date", col, "Sales"]].copy()
    d["P"] = d["Date"].dt.to_period("M").dt.start_time
    mat = d.pivot_table(index=col, columns="P", values="Sales", aggfunc="sum", fill_value=0.0)
    full = pd.date_range(d["P"].min(), d["P"].max(), freq="MS")
    return mat.reindex(columns=full, fill_value=0.0)


def build_features(df: pd.DataFrame, entity: str) -> tuple[pd.DataFrame, bool]:
    """Entity-level feature table using only columns the dataset really has."""
    if entity not in df.columns:
        raise SegmentationError(f"This dataset has no {entity} column, so {entity.lower()} segmentation is not available.")
    g = df.groupby(entity)
    feats = pd.DataFrame({"Total Sales": g["Sales"].sum()})
    if "Quantity" in df.columns and df["Quantity"].notna().any():
        feats["Quantity"] = g["Quantity"].sum()
    feats["Orders"] = g["OrderID"].nunique() if "OrderID" in df.columns else g.size()
    feats["Avg Order Value"] = feats["Total Sales"] / feats["Orders"].replace(0, np.nan)
    end = df["Date"].max()
    feats["Recency (days)"] = (end - g["Date"].max()).dt.days.astype(float)

    mat = _monthly_matrix(df, entity)
    n_months = mat.shape[1]
    if entity != "Customer" and n_months >= 6:  # customers use classic RFM-style features only
        mean = mat.mean(axis=1).replace(0, np.nan)
        feats["Demand CV"] = mat.std(axis=1, ddof=0) / mean
        feats["Active Share %"] = (mat != 0).mean(axis=1) * 100
        third = max(1, n_months // 3)
        first, last = mat.iloc[:, :third].mean(axis=1), mat.iloc[:, -third:].mean(axis=1)
        feats["Growth %"] = ((last - first) / mean * 100).clip(-300, 300)
    rfm = entity == "Customer"
    if rfm:
        feats = feats.rename(columns={"Orders": "Frequency", "Total Sales": "Monetary"})
    return feats.replace([np.inf, -np.inf], np.nan), rfm


def _prepare_matrix(feats: pd.DataFrame, rfm: bool) -> tuple[np.ndarray, list[str], dict[str, str]]:
    dropped: dict[str, str] = {}
    use = []
    for c in feats.columns:
        s = feats[c]
        if s.isna().mean() > 0.3:
            dropped[c] = "more than 30% missing"
        elif s.nunique(dropna=True) < 2:
            dropped[c] = "constant (no information)"
        else:
            use.append(c)
    X = feats[use].copy()
    X = X.fillna(X.median())
    transformed = []
    for c in use:
        sk = X[c].skew()
        if abs(sk) > 1:  # signed log transform for heavily skewed features
            X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
            transformed.append(c)
    Z = pd.DataFrame(StandardScaler().fit_transform(X), columns=use, index=X.index)
    corr = Z.corr().abs()
    for i, a in enumerate(use):  # drop near-duplicate features so one concept is not double-counted
        for b in use[i + 1:]:
            if a in Z.columns and b in Z.columns and corr.loc[a, b] > 0.95:
                Z = Z.drop(columns=b)
                dropped[b] = f"almost identical to {a} (correlation > 0.95)"
    final = list(Z.columns)
    if len(final) < 2:
        raise SegmentationError("Fewer than two informative features are available for this dataset, so clustering would not be meaningful.")
    return Z.to_numpy(), final, dropped | ({"__transformed__": ", ".join(transformed)} if transformed else {})


# ----------------------------------------------------------------------------- clustering
def _choose_k(Z: np.ndarray, k_max: int, seed: int = 42) -> tuple[pd.DataFrame, int]:
    n = len(Z)
    k_max = max(2, min(k_max, MAX_K, n - 1))
    rows: list[dict] = []
    sample = None
    if n > 5000:
        sample = np.random.default_rng(seed).choice(n, 5000, replace=False)
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        lab = km.fit_predict(Z)
        if len(set(lab)) < 2:
            continue
        sil = silhouette_score(Z[sample], lab[sample]) if sample is not None else silhouette_score(Z, lab)
        rows.append({"k": k, "Silhouette": float(sil), "Inertia": float(km.inertia_)})
    scores = pd.DataFrame(rows)
    best = int(scores.loc[scores["Silhouette"].idxmax(), "k"])
    # k = 2 often wins on silhouette alone but is rarely useful for business segmentation:
    # prefer k = 3 when its silhouette is within 0.02 of the best score.
    if best == 2 and (scores["k"] == 3).any():
        s2 = float(scores.loc[scores["k"] == 2, "Silhouette"].iloc[0])
        s3 = float(scores.loc[scores["k"] == 3, "Silhouette"].iloc[0])
        if s3 >= s2 - 0.02:
            best = 3
    return scores, best


def _label_clusters(zc: pd.DataFrame, entity: str) -> dict[int, str]:
    """Assign human-readable names from the cluster profile (mean z-score per feature)."""
    def col(*names):
        have = [n for n in names if n in zc.columns]
        return zc[have].mean(axis=1) if have else pd.Series(0.0, index=zc.index)

    labels: dict[int, str] = {}
    if entity == "Customer":
        value = col("Monetary", "Frequency", "Avg Order Value", "Quantity")
        recency = col("Recency (days)")
        order = value.sort_values(ascending=False).index.tolist()
        labels[order[0]] = "High-Value Customers"
        rest = [c for c in order[1:]]
        if rest:
            lapsed = recency[rest].idxmax()
            if recency[lapsed] > 0.4:
                labels[lapsed] = "Lapsed / At-Risk Customers"
        rest = [c for c in rest if c not in labels]
        if len(rest) >= 2:
            labels[min(rest, key=lambda c: value[c])] = "Low-Engagement Customers"
        for c in rest:
            labels.setdefault(c, "Regular Customers")
    else:
        volume = col("Total Sales", "Quantity", "Orders")
        cv, growth = col("Demand CV"), col("Growth %")
        order = volume.sort_values(ascending=False).index.tolist()
        labels[order[0]] = f"High-Demand {entity}s"
        if len(order) > 1:
            labels[order[-1]] = f"Low-Demand {entity}s"
        mid = [c for c in order if c not in labels]
        if mid:
            if "Demand CV" in zc.columns:
                v = cv[mid].idxmax()
                if cv[v] > 0.4:
                    labels[v] = f"Volatile-Demand {entity}s"
            mid = [c for c in mid if c not in labels]
        if mid and "Growth %" in zc.columns:
            up, down = growth[mid].idxmax(), growth[mid].idxmin()
            if growth[up] > 0.4:
                labels[up] = f"Growing {entity}s"
            elif growth[down] < -0.4:
                labels[down] = f"Declining {entity}s"
            mid = [c for c in mid if c not in labels]
        for c in mid:
            labels[c] = f"Steady Mid-Volume {entity}s"
    # make names unique
    seen: dict[str, int] = {}
    out = {}
    for c in sorted(labels):
        name = labels[c]
        seen[name] = seen.get(name, 0) + 1
        out[c] = name if seen[name] == 1 else f"{name} ({seen[name]})"
    return out


def _explain(raw: pd.DataFrame, assign: pd.Series, name: str, cluster: int) -> str:
    members = raw[assign == cluster]
    overall = raw.median(numeric_only=True)
    parts = []
    ratios = {}
    for c in raw.columns:
        base = overall[c]
        if abs(base) > 1e-9:
            ratios[c] = (members[c].median() - base) / abs(base)
    top = sorted(ratios.items(), key=lambda kv: -abs(kv[1]))[:3]
    for c, r in top:
        parts.append(f"{c}: median {members[c].median():,.1f} vs {overall[c]:,.1f} overall ({r * 100:+.0f}%)")
    return f"{name} - {len(members):,} members. " + "; ".join(parts) + "."


def segment(df: pd.DataFrame, entity: str = "Product", k: int | None = None, k_max: int = 6, seed: int = 42) -> SegmentationResult:
    feats, rfm = build_features(df, entity)
    if len(feats) < MIN_ENTITIES:
        raise SegmentationError(f"Only {len(feats)} distinct {entity.lower()}s were found; at least {MIN_ENTITIES} are needed for clustering.")
    Z, used, dropped = _prepare_matrix(feats, rfm)
    transformed = dropped.pop("__transformed__", "")
    scores, best_k = _choose_k(Z, k_max, seed)
    if scores.empty:
        raise SegmentationError("Clustering did not produce more than one group - the data may be too uniform.")
    chosen = int(k) if k else best_k
    km = KMeans(n_clusters=chosen, n_init=10, random_state=seed).fit(Z)
    lab = km.labels_
    zdf = pd.DataFrame(Z, columns=used, index=feats.index)
    zc = zdf.groupby(lab).mean()
    names = _label_clusters(zc, entity)

    raw = feats[used].copy()
    assign = pd.Series(lab, index=feats.index)
    seg_name = assign.map(names)
    result = feats.copy()
    result.insert(0, "Segment", seg_name)
    result.insert(0, "Cluster", lab)
    total_sales_col = "Monetary" if rfm else "Total Sales"
    prof_rows = []
    for c in sorted(names):
        mem = result[result["Cluster"] == c]
        row = {"Segment": names[c], "Members": len(mem), "Share of members %": len(mem) / len(result) * 100}
        if total_sales_col in mem:
            row["Share of sales %"] = mem[total_sales_col].sum() / result[total_sales_col].sum() * 100
        for f in feats.columns:
            row[f"Median {f}"] = mem[f].median()
        prof_rows.append(row)
    profile = pd.DataFrame(prof_rows).sort_values("Share of sales %", ascending=False) if "Share of sales %" in pd.DataFrame(prof_rows) else pd.DataFrame(prof_rows)
    explanations = {names[c]: _explain(raw, assign, names[c], c) for c in sorted(names)}

    pca = PCA(n_components=2, random_state=seed).fit(Z)
    pts = pca.transform(Z)
    pdf = pd.DataFrame({"PC1": pts[:, 0], "PC2": pts[:, 1], "Segment": seg_name.to_numpy(), entity: feats.index})
    if len(pdf) > 5000:
        pdf = pdf.sample(5000, random_state=seed)

    notes = [f"Features used: {', '.join(used)}."]
    if transformed:
        notes.append(f"Log-transformed (heavily skewed): {transformed}.")
    if dropped:
        notes.append("Features not used: " + "; ".join(f"{k_} ({v})" for k_, v in dropped.items()) + ".")
    notes.append(f"Number of segments: silhouette analysis was run for k = 2..{scores['k'].max()}; the highest score is chosen, except that k = 3 is preferred over k = 2 when its score is within 0.02 (more useful for business segmentation)"
                 + (f". Suggested k = {best_k}; you selected k = {chosen}." if k and k != best_k else f". Selected k = {chosen}."))
    best_sil = float(scores.set_index("k").loc[chosen, "Silhouette"])
    if best_sil < 0.25:
        notes.append(f"The silhouette score is low ({best_sil:.2f}): the groups overlap, so segments are a convenient grouping rather than clearly separated clusters.")
    notes.append(f"PCA is used only to draw the clusters in 2D (PC1+PC2 explain {pca.explained_variance_ratio_[:2].sum() * 100:.0f}% of the variance); clustering itself uses all features.")
    return SegmentationResult(entity, feats, used, dropped, scores, chosen, result, profile, explanations, pdf,
                              (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1])), notes, rfm)


# ----------------------------------------------------------------------------- ABC / XYZ
def abc_xyz(df: pd.DataFrame, entity: str = "Product") -> tuple[pd.DataFrame, list[str]]:
    """ABC (value) x XYZ (demand variability) classification. Only reliable with >= 12 months of data."""
    notes: list[str] = []
    if entity not in df.columns:
        raise SegmentationError(f"No {entity} column available.")
    mat = _monthly_matrix(df, entity)
    if mat.shape[1] < 12:
        raise SegmentationError("ABC/XYZ analysis needs at least 12 months of history to judge demand variability reliably.")
    total = mat.sum(axis=1).sort_values(ascending=False)
    share = total / total.sum() * 100
    cum = share.cumsum()
    abc = np.where(cum <= 80, "A", np.where(cum <= 95, "B", "C"))
    abc[0] = "A"
    active = (mat != 0).sum(axis=1)
    cv = (mat.std(axis=1, ddof=0) / mat.mean(axis=1).replace(0, np.nan)).reindex(total.index)
    xyz = pd.Series(np.where(cv < 0.5, "X", np.where(cv < 1.0, "Y", "Z")), index=total.index)
    xyz[active.reindex(total.index) < 3] = "n/a"
    out = pd.DataFrame({"Total Sales": total, "Share %": share, "Cum. share %": cum, "ABC": abc, "Demand CV": cv, "XYZ": xyz, "Active months": active.reindex(total.index)})
    out["Class"] = out["ABC"] + np.where(out["XYZ"] == "n/a", "", out["XYZ"])
    notes.append("ABC by cumulative sales share (A = top 80%, B = next 15%, C = last 5%). XYZ by coefficient of variation of monthly sales (X < 0.5 stable, Y < 1.0 variable, Z >= 1.0 erratic); items sold in fewer than 3 months are not classified.")
    return out, notes
