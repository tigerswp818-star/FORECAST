"""CSV / Excel export helpers."""
from __future__ import annotations

import io
from typing import Dict, Optional

import pandas as pd


def forecast_to_csv_bytes(forecast_df: pd.DataFrame) -> bytes:
    return forecast_df.to_csv(index=False).encode("utf-8-sig")


def forecast_to_excel_bytes(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    metrics: Optional[Dict[str, float]] = None,
    model_name: str = "",
) -> bytes:
    """Single-item Excel: history, forecast, model+metrics on separate sheets."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        history_df.to_excel(writer, sheet_name="ประวัติการเบิก", index=False)
        forecast_df.to_excel(writer, sheet_name="พยากรณ์", index=False)
        meta = pd.DataFrame(
            [{"โมเดล": model_name, **(metrics or {})}]
        )
        meta.to_excel(writer, sheet_name="โมเดลและความแม่นยำ", index=False)
    buf.seek(0)
    return buf.read()


def multi_item_forecast_to_excel(table: pd.DataFrame) -> bytes:
    """Excel export for the multi-item forecast table."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        table.to_excel(writer, sheet_name="พยากรณ์หลายรายการ", index=False)
    buf.seek(0)
    return buf.read()


def dashboard_summary_to_excel(
    summary: Dict[str, object],
    top_qty: pd.DataFrame,
    top_freq: pd.DataFrame,
    top_cust: pd.DataFrame,
    top_jobs_df: pd.DataFrame,
    monthly: pd.DataFrame,
) -> bytes:
    """Excel export for the overview/historical-analysis dashboards."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        pd.DataFrame(
            [{"รายการ": k, "ค่า": v} for k, v in summary.items()]
        ).to_excel(writer, sheet_name="สรุปข้อมูล", index=False)
        top_qty.to_excel(writer, sheet_name="Top จำนวนเบิก", index=False)
        top_freq.to_excel(writer, sheet_name="Top จำนวนครั้ง", index=False)
        top_cust.to_excel(writer, sheet_name="Top ลูกค้า", index=False)
        top_jobs_df.to_excel(writer, sheet_name="Top งาน", index=False)
        monthly.to_excel(writer, sheet_name="แนวโน้มรายเดือน", index=False)
    buf.seek(0)
    return buf.read()
