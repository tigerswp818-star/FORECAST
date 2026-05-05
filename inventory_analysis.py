"""Historical analysis and stock-recommendation calculations."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def top_items_by_quantity(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["item_code", "item_name", "quantity"])
    g = (
        df.groupby(["item_code", "item_name"], dropna=False)["quantity"]
        .sum()
        .reset_index()
        .sort_values("quantity", ascending=False)
        .head(n)
    )
    return g


def top_items_by_frequency(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["item_code", "item_name", "transactions"])
    g = (
        df.groupby(["item_code", "item_name"], dropna=False)["quantity"]
        .count()
        .reset_index()
        .rename(columns={"quantity": "transactions"})
        .sort_values("transactions", ascending=False)
        .head(n)
    )
    return g


def top_customers(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df.empty or "customer" not in df.columns:
        return pd.DataFrame(columns=["customer", "quantity"])
    g = (
        df.dropna(subset=["customer"])
        .groupby("customer")["quantity"].sum()
        .reset_index()
        .sort_values("quantity", ascending=False)
        .head(n)
    )
    return g


def top_jobs(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if df.empty or "job_no" not in df.columns:
        return pd.DataFrame(columns=["job_no", "quantity"])
    g = (
        df.dropna(subset=["job_no"])
        .groupby("job_no")["quantity"].sum()
        .reset_index()
        .sort_values("quantity", ascending=False)
        .head(n)
    )
    return g


def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["month", "quantity"])
    s = df.set_index(pd.to_datetime(df["date"]))["quantity"]
    out = s.resample("MS").sum().reset_index()
    out.columns = ["month", "quantity"]
    return out


def yearly_trend(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["year", "quantity"])
    s = df.set_index(pd.to_datetime(df["date"]))["quantity"]
    out = s.resample("YS").sum().reset_index()
    out.columns = ["year", "quantity"]
    out["year"] = out["year"].dt.year
    return out


def quantity_by_unit(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "unit" not in df.columns:
        return pd.DataFrame(columns=["unit", "quantity"])
    return (
        df.dropna(subset=["unit"]).groupby("unit")["quantity"]
        .sum().reset_index().sort_values("quantity", ascending=False)
    )


def documents_per_month(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "doc_no" not in df.columns:
        return pd.DataFrame(columns=["month", "documents"])
    s = df.dropna(subset=["doc_no"]).copy()
    s["month"] = pd.to_datetime(s["date"]).dt.to_period("M").dt.to_timestamp()
    out = s.groupby("month")["doc_no"].nunique().reset_index()
    out.columns = ["month", "documents"]
    return out


def safety_stock(std_usage: float, z: float = 1.65) -> float:
    """Safety stock = z * std_dev of historical usage. Default z=1.65 (≈95%)."""
    if not np.isfinite(std_usage) or std_usage < 0:
        return 0.0
    return float(z * std_usage)


def reorder_point(forecast_demand: float, safety: float) -> float:
    if not np.isfinite(forecast_demand):
        forecast_demand = 0.0
    return float(max(0.0, forecast_demand) + max(0.0, safety))


def risk_level(forecast_demand: float, historical_avg: float) -> str:
    """Risk classification used in stock recommendation tables."""
    if historical_avg <= 0 or not np.isfinite(historical_avg):
        if forecast_demand > 0:
            return "สูง"
        return "ต่ำ"
    ratio = forecast_demand / historical_avg
    if ratio > 1.30:
        return "สูง"
    if ratio > 1.10:
        return "กลาง"
    return "ต่ำ"


def build_stock_recommendation(
    history: pd.Series,
    forecast: pd.Series,
) -> Dict[str, float]:
    """Compute the stock recommendation fields for a single item series."""
    if history is None or len(history) == 0:
        avg = std = latest = 0.0
    else:
        vals = history.astype(float).values
        avg = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        latest = float(vals[-1])
    fc_total = float(np.sum(forecast.values)) if len(forecast) else 0.0
    fc_avg = float(np.mean(forecast.values)) if len(forecast) else 0.0
    safety = safety_stock(std)
    rop = reorder_point(fc_avg, safety)
    return {
        "historical_avg": avg,
        "historical_std": std,
        "latest": latest,
        "forecast_total": fc_total,
        "forecast_avg": fc_avg,
        "safety_stock": safety,
        "reorder_point": rop,
        "risk": risk_level(fc_avg, avg),
    }
