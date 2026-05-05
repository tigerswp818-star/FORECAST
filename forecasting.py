"""Time series preparation and forecasting models for withdrawal data."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from metrics import evaluate

# statsmodels is optional at import-time so the app can fall back gracefully.
try:
    from statsmodels.tsa.holtwinters import (
        ExponentialSmoothing,
        SimpleExpSmoothing,
    )
    _HAS_STATSMODELS = True
except Exception:  # pragma: no cover - import guard
    _HAS_STATSMODELS = False


FREQ_MAP = {"daily": "D", "weekly": "W", "monthly": "MS"}
FREQ_LABEL_TH = {"daily": "รายวัน", "weekly": "รายสัปดาห์", "monthly": "รายเดือน"}


@dataclass
class ForecastResult:
    history: pd.Series           # Aggregated historical series.
    test_actual: pd.Series       # Held-out actuals (may be empty).
    test_pred: pd.Series         # Predictions on the held-out period.
    forecast: pd.Series          # Future forecast.
    model_name: str
    metrics: Dict[str, float]
    fallback_used: bool = False
    message: str = ""


def aggregate_item_series(
    df: pd.DataFrame,
    item_code: Optional[str] = None,
    item_name: Optional[str] = None,
    frequency: str = "monthly",
    mode: str = "sum",
) -> pd.Series:
    """Aggregate a single item's withdrawals to the chosen frequency.

    ``mode`` is either ``"sum"`` (sum quantity) or ``"count"`` (count rows).
    Missing periods are filled with zero so the model gets an even grid.
    """
    if frequency not in FREQ_MAP:
        raise ValueError(f"frequency ต้องเป็นหนึ่งใน {list(FREQ_MAP)}")

    work = df.copy()
    if item_code:
        work = work[work["item_code"] == item_code]
    elif item_name:
        work = work[work["item_name"] == item_name]
    if work.empty:
        return pd.Series(dtype=float)

    work = work.dropna(subset=["date"])
    work = work.set_index(pd.to_datetime(work["date"]))

    rule = FREQ_MAP[frequency]
    if mode == "count":
        series = work["quantity"].resample(rule).count().astype(float)
    else:
        series = work["quantity"].resample(rule).sum().astype(float)

    if series.empty:
        return series

    full_idx = pd.date_range(series.index.min(), series.index.max(), freq=rule)
    series = series.reindex(full_idx, fill_value=0.0)
    series.index.name = "date"
    series.name = "quantity"
    return series


def _split_train_test(series: pd.Series, frequency: str) -> Tuple[pd.Series, pd.Series]:
    """Split into train/test. Returns (train, test); test may be empty."""
    n = len(series)
    if n < 6:
        return series, series.iloc[0:0]
    if frequency == "monthly" and n >= 12:
        test_size = min(6, max(3, n // 5))
    else:
        test_size = max(1, int(round(n * 0.2)))
    test_size = min(test_size, n - 3)  # keep at least 3 train points
    if test_size <= 0:
        return series, series.iloc[0:0]
    return series.iloc[:-test_size], series.iloc[-test_size:]


def _fit_predict(
    train: pd.Series,
    horizon: int,
    frequency: str,
) -> Tuple[np.ndarray, str, bool, str]:
    """Fit the best available model, returning (forecast, model_name, fallback, msg)."""
    n = len(train)
    msg = ""
    fallback = False

    if n == 0:
        return np.zeros(horizon), "ไม่มีข้อมูล", True, "ข้อมูลไม่เพียงพอสำหรับพยากรณ์"

    if n < 6 or not _HAS_STATSMODELS:
        window = min(3, n)
        avg = float(train.tail(window).mean())
        return (np.full(horizon, avg), "Moving Average", False if n < 6 else True,
                "ข้อมูลน้อย ใช้ค่าเฉลี่ยเคลื่อนที่")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if frequency == "monthly" and n >= 24:
                model = ExponentialSmoothing(
                    train, trend="add", seasonal="add", seasonal_periods=12,
                    initialization_method="estimated",
                ).fit(optimized=True)
                name = "Holt-Winters (trend+seasonal)"
            elif n >= 24:
                model = ExponentialSmoothing(
                    train, trend="add",
                    initialization_method="estimated",
                ).fit(optimized=True)
                name = "Exponential Smoothing (trend)"
            else:
                model = SimpleExpSmoothing(
                    train, initialization_method="estimated",
                ).fit(optimized=True)
                name = "Simple Exponential Smoothing"
            forecast = np.asarray(model.forecast(horizon), dtype=float)
            if not np.all(np.isfinite(forecast)):
                raise ValueError("forecast contained non-finite values")
            return forecast, name, False, msg
    except Exception as exc:  # noqa: BLE001
        fallback = True
        msg = f"โมเดลหลักผิดพลาด ใช้โมเดลสำรอง ({exc})"
        window = min(3, n)
        avg = float(train.tail(window).mean())
        return np.full(horizon, avg), "Moving Average (fallback)", fallback, msg


def forecast_series(
    series: pd.Series,
    horizon: int,
    frequency: str,
) -> ForecastResult:
    """Run a full forecast: split, evaluate on held-out, then forecast horizon."""
    if series is None or series.empty:
        return ForecastResult(
            history=pd.Series(dtype=float),
            test_actual=pd.Series(dtype=float),
            test_pred=pd.Series(dtype=float),
            forecast=pd.Series(dtype=float),
            model_name="ไม่มีข้อมูล",
            metrics={"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")},
            fallback_used=True,
            message="ไม่มีข้อมูลเพียงพอ",
        )

    train, test = _split_train_test(series, frequency)
    metrics = {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan")}
    test_pred = pd.Series(dtype=float)
    if len(test) > 0:
        test_fc, _, _, _ = _fit_predict(train, len(test), frequency)
        test_pred = pd.Series(test_fc, index=test.index)
        metrics = evaluate(test.values, test_fc)

    fc_values, name, fallback, msg = _fit_predict(series, horizon, frequency)
    rule = FREQ_MAP[frequency]
    last = series.index[-1]
    future_idx = pd.date_range(
        start=last + pd.tseries.frequencies.to_offset(rule),
        periods=horizon,
        freq=rule,
    )
    forecast = pd.Series(np.maximum(fc_values, 0.0), index=future_idx, name="forecast")

    return ForecastResult(
        history=series,
        test_actual=test,
        test_pred=test_pred,
        forecast=forecast,
        model_name=name,
        metrics=metrics,
        fallback_used=fallback,
        message=msg,
    )


def horizon_to_periods(horizon_label: str, frequency: str) -> int:
    """Convert a UI horizon label to the number of periods at the chosen freq."""
    days = {
        "7 วัน": 7, "14 วัน": 14, "30 วัน": 30, "90 วัน": 90,
        "6 เดือน": 180, "12 เดือน": 365,
    }.get(horizon_label, 30)
    if frequency == "daily":
        return days
    if frequency == "weekly":
        return max(1, days // 7)
    return max(1, days // 30)
