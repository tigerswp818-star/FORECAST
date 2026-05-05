"""Forecast accuracy metrics that handle zero-actuals safely."""
from __future__ import annotations

from typing import Dict

import numpy as np


def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def safe_mape(y_true, y_pred, eps: float = 1.0) -> float:
    """Mean Absolute Percentage Error that ignores zero actuals.

    Falls back to a dampened error using ``eps`` when every actual is zero,
    so the metric never produces inf or NaN for non-empty inputs.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return float("nan")
    mask = y_true != 0
    if mask.any():
        pct = np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100.0
        return float(np.mean(pct))
    denom = np.maximum(np.abs(y_true), eps)
    pct = np.abs((y_true - y_pred) / denom) * 100.0
    return float(np.mean(pct))


def evaluate(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": safe_mape(y_true, y_pred),
    }
