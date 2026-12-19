"""Automatic column detection ("schema mapping") for sales datasets."""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd

# Synonym order encodes priority (earlier = preferred).
FIELD_SPECS: dict[str, dict] = {
    "date": {
        "label": "Date", "required": True, "kind": "date",
        "synonyms": ["order date", "date", "transaction date", "invoice date", "sale date", "sales date",
                     "purchase date", "order datetime", "datetime", "timestamp", "txn date", "bill date",
                     "created at", "created date", "posting date", "date of sale"],
        "avoid": ["ship", "delivery", "due", "birth", "expiry", "update", "modified", "return"],
    },
    "sales": {
        "label": "Sales / Revenue", "required": True, "kind": "numeric",
        "synonyms": ["sales", "revenue", "total sales", "sales amount", "net sales", "total revenue", "total amount",
                     "amount", "gross sales", "turnover", "order value", "line total", "sale amount",
                     "total price", "net revenue", "sales value", "invoice amount"],
        "avoid": ["profit", "margin", "cost", "discount", "tax", "unit", "per", "rep", "target", "budget", "return", "refund"],
    },
    "quantity": {
        "label": "Quantity", "required": False, "kind": "numeric",
        "synonyms": ["quantity", "units sold", "qty", "units", "quantity sold", "order quantity", "quantity ordered",
                     "number of units", "items sold", "unit sold", "volume"],
        "avoid": ["price", "cost", "return"],
    },
    "product": {
        "label": "Product", "required": False, "kind": "text",
        "synonyms": ["product name", "product", "item name", "item", "product id", "sku", "product code", "item code",
                     "item description", "description", "article", "stock code"],
        "avoid": ["category", "type", "line", "group"],
    },
    "category": {
        "label": "Category", "required": False, "kind": "text",
        "synonyms": ["category", "product category", "item category", "product type", "department", "product group",
                     "product line", "segment"],
        "avoid": ["sub"],
    },
    "region": {
        "label": "Region / Location", "required": False, "kind": "text",
        "synonyms": ["region", "location", "territory", "state", "area", "market", "zone", "country", "store",
                     "branch", "city"],
        "avoid": ["postal", "zip", "code", "address"],
    },
    "customer": {
        "label": "Customer", "required": False, "kind": "text",
        "synonyms": ["customer id", "customer", "client id", "customer name", "client", "cust id", "customer no",
                     "customer number", "buyer", "account id", "account"],
        "avoid": ["segment", "type"],
    },
    "order_id": {
        "label": "Order / Transaction ID", "required": False, "kind": "text",
        "synonyms": ["order id", "invoice id", "transaction id", "invoice no", "invoice number", "order number",
                     "order no", "receipt id", "transaction no", "invoice", "order", "receipt number"],
        "avoid": ["date", "status", "priority"],
    },
    "profit": {
        "label": "Profit", "required": False, "kind": "numeric",
        "synonyms": ["profit", "net profit", "gross profit", "profit amount", "margin amount", "earnings", "margin"],
        "avoid": ["percent", "pct", "ratio", "%"],
    },
}

FIELD_ORDER = list(FIELD_SPECS)


@dataclass
class Suggestion:
    field: str
    column: str | None
    score: float
    confidence: str  # "High" | "Medium" | "Low" | "None"


def normalize(name: str) -> str:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    s = re.sub(r"[^a-zA-Z0-9%]+", " ", s).strip().lower()
    return re.sub(r"\s+", " ", s)


def _name_score(col_norm: str, spec: dict) -> float:
    toks = col_norm.split()
    if any(a in toks or (len(a) > 3 and a in col_norm) for a in spec["avoid"]):
        # an "avoid" token is only fatal when the column is not itself an exact synonym
        if col_norm not in spec["synonyms"]:
            return 0.0
    best = 0.0
    for idx, syn in enumerate(spec["synonyms"]):
        penalty = 0.004 * idx
        if col_norm == syn:
            best = max(best, 1.0 - penalty)
            continue
        syn_toks = syn.split()
        n = len(syn_toks)
        if any(toks[i:i + n] == syn_toks for i in range(len(toks) - n + 1)):
            best = max(best, 0.82 - penalty)
            continue
        ratio = SequenceMatcher(None, col_norm, syn).ratio()
        if ratio >= 0.85:
            best = max(best, 0.7 * ratio - penalty)
    return best


def _non_null_sample(s: pd.Series, n: int = 300) -> pd.Series:
    s = s.dropna()
    if len(s) > n:
        s = s.sample(n, random_state=0)
    return s


def _date_parse_rate(s: pd.Series) -> float:
    if pd.api.types.is_datetime64_any_dtype(s):
        return 1.0
    if pd.api.types.is_numeric_dtype(s):
        return 0.0
    samp = _non_null_sample(s).astype(str)
    if samp.empty:
        return 0.0
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(samp, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def _numeric_rate(s: pd.Series) -> float:
    from .preprocessing import coerce_numeric

    if pd.api.types.is_bool_dtype(s):
        return 0.0
    if pd.api.types.is_numeric_dtype(s):
        return 1.0
    samp = _non_null_sample(s)
    if samp.empty:
        return 0.0
    return float(coerce_numeric(samp).notna().mean())


def _content_ok(s: pd.Series, kind: str) -> bool:
    if kind == "date":
        return _date_parse_rate(s) >= 0.8
    if kind == "numeric":
        return _numeric_rate(s) >= 0.8
    return s.notna().any()


def _confidence(score: float) -> str:
    return "High" if score >= 0.9 else "Medium" if score >= 0.75 else "Low"


def detect_mapping(df: pd.DataFrame) -> dict[str, Suggestion]:
    """Suggest a column for every standard field using names first, then content checks."""
    norm = {c: normalize(c) for c in df.columns}
    candidates: list[tuple[float, str, str]] = []
    for field, spec in FIELD_SPECS.items():
        for col, n in norm.items():
            sc = _name_score(n, spec)
            if sc >= 0.55 and _content_ok(df[col], spec["kind"]):
                candidates.append((sc, field, col))
    candidates.sort(key=lambda t: (-t[0], FIELD_ORDER.index(t[1])))
    used_cols: set[str] = set()
    result: dict[str, Suggestion] = {f: Suggestion(f, None, 0.0, "None") for f in FIELD_SPECS}
    for sc, field, col in candidates:
        if result[field].column is None and col not in used_cols:
            result[field] = Suggestion(field, col, sc, _confidence(sc))
            used_cols.add(col)
    # Fallback: a genuine datetime column when no date column was recognised by name.
    if result["date"].column is None:
        for col in df.columns:
            if col not in used_cols and pd.api.types.is_datetime64_any_dtype(df[col]):
                result["date"] = Suggestion("date", col, 0.6, "Low")
                used_cols.add(col)
                break
    return result


def suggestions_to_mapping(sugg: dict[str, Suggestion]) -> dict[str, str | None]:
    return {f: s.column for f, s in sugg.items()}


def validate_mapping(mapping: dict[str, str | None], df: pd.DataFrame) -> list[str]:
    """Return a list of blocking problems with a (possibly user-edited) mapping."""
    problems: list[str] = []
    for field, spec in FIELD_SPECS.items():
        col = mapping.get(field)
        if spec["required"] and not col:
            problems.append(f"A **{spec['label']}** column is required.")
        if col and col not in df.columns:
            problems.append(f"Column '{col}' (for {spec['label']}) does not exist in the file.")
    chosen = [c for c in mapping.values() if c]
    dupes = sorted({c for c in chosen if chosen.count(c) > 1})
    for c in dupes:
        fields = [FIELD_SPECS[f]["label"] for f, col in mapping.items() if col == c]
        problems.append(f"Column '{c}' is assigned to more than one field ({', '.join(fields)}).")
    return problems
