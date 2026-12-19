"""Shared constants and small helpers (no Streamlit dependency)."""
from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = ROOT / "sample_data" / "superstore.csv"
ASSETS = ROOT / "assets"

MAX_FILE_MB = 50
MAX_ROWS = 500_000

# Standard field keys -> column names used in the processed dataset.
STD_COLS = {
    "date": "Date",
    "sales": "Sales",
    "quantity": "Quantity",
    "product": "Product",
    "category": "Category",
    "region": "Region",
    "customer": "Customer",
    "order_id": "OrderID",
    "profit": "Profit",
}

FREQ_LABELS = {"D": "Daily", "W": "Weekly", "M": "Monthly"}
# pandas offset aliases that are stable across pandas 2.x / 3.x
FREQ_RULE = {"D": "D", "W": "W-MON", "M": "MS"}
SEASON_PERIOD = {"D": 7, "W": 52, "M": 12}


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"demandiq.{name}")
    if not logging.getLogger("demandiq").handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root = logging.getLogger("demandiq")
        root.addHandler(handler)
        root.setLevel(logging.INFO)
    return logger


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def stable_hash(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def fmt_num(x, decimals: int = 0) -> str:
    """Compact number formatting: 1.2K, 3.4M, 5.6B."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    a = abs(x)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= limit:
            return f"{x / limit:,.{max(decimals, 1)}f}{suffix}"
    return f"{x:,.{decimals}f}"


def fmt_money(x, currency: str = "", decimals: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    sign = "-" if x < 0 else ""
    return f"{sign}{currency}{fmt_num(abs(x), decimals)}"


def fmt_pct(x, decimals: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)) or math.isinf(x):
        return "n/a"
    return f"{x:+.{decimals}f}%" if decimals >= 0 else f"{x}%"


def fmt_share(x, decimals: int = 1) -> str:
    """Plain percentage without sign (for shares)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{decimals}f}%"
