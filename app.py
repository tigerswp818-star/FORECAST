"""Streamlit UI (Thai) for the withdrawal forecasting app."""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_utils as du
import forecasting as fc
import inventory_analysis as ia
import reporting as rep


st.set_page_config(
    page_title="ระบบวิเคราะห์และพยากรณ์การเบิกสินค้า",
    page_icon="📦",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "raw_df": None,            # Raw DataFrame from upload.
        "uploaded_name": None,
        "mapping": {},             # Column mapping (internal_key -> file column).
        "clean_df": None,          # Cleaned, canonicalized DataFrame.
        "report": None,            # CleaningReport.
        "outliers_mask": None,     # Bool mask aligned with clean_df.
        "exclude_outliers": False,
        "single_forecast": None,   # ForecastResult cache.
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    df = du.read_uploaded_file(file_bytes, filename)
    return du.clean_column_names(df)


def _active_df() -> Optional[pd.DataFrame]:
    """Return cleaned df with outliers optionally removed."""
    df = st.session_state.get("clean_df")
    if df is None:
        return None
    if st.session_state.get("exclude_outliers") and st.session_state.get("outliers_mask") is not None:
        return df.loc[~st.session_state["outliers_mask"]].reset_index(drop=True)
    return df


def _format_number(x) -> str:
    if x is None or (isinstance(x, float) and (pd.isna(x) or not np.isfinite(x))):
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if isinstance(x, float):
        return f"{x:,.2f}"
    return str(x)


def _require_data() -> bool:
    if _active_df() is None or _active_df().empty:
        st.warning("กรุณาอัปโหลดไฟล์และตั้งค่าคอลัมน์ก่อนใช้งานหน้านี้")
        return False
    return True


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("📦 ระบบพยากรณ์การเบิก")
PAGES = [
    "1. อัปโหลดข้อมูล",
    "2. ตั้งค่าคอลัมน์",
    "3. ภาพรวมข้อมูล",
    "4. วิเคราะห์ย้อนหลัง",
    "5. พยากรณ์รายสินค้า",
    "6. พยากรณ์หลายรายการ",
    "7. แนะนำการเตรียมสต็อก",
    "8. ดาวน์โหลดรายงาน",
]
page = st.sidebar.radio("เมนู", PAGES)
st.sidebar.markdown("---")
if st.session_state.get("uploaded_name"):
    st.sidebar.caption(f"ไฟล์ปัจจุบัน: **{st.session_state['uploaded_name']}**")
st.sidebar.checkbox(
    "ตัดข้อมูลผิดปกติ (outliers) ออกจากการพยากรณ์",
    key="exclude_outliers",
)


# ---------------------------------------------------------------------------
# Page 1: Upload
# ---------------------------------------------------------------------------
def page_upload() -> None:
    st.header("1. อัปโหลดข้อมูลการเบิก")
    st.write(
        "รองรับไฟล์ Excel (.xlsx, .xls) และ CSV ขนาดไม่เกินประมาณ 100,000 แถว "
        "ระบบรองรับภาษาไทย (UTF-8 with BOM, TIS-620, CP874)"
    )

    sample_path = os.path.join(os.path.dirname(__file__), "data", "sample_withdrawal.csv")
    col1, col2 = st.columns([3, 1])
    with col1:
        uploaded = st.file_uploader(
            "เลือกไฟล์รายการเบิก", type=["csv", "xlsx", "xls"]
        )
    with col2:
        if os.path.exists(sample_path):
            with open(sample_path, "rb") as fh:
                st.download_button(
                    "ดาวน์โหลดไฟล์ตัวอย่าง",
                    data=fh.read(),
                    file_name="sample_withdrawal.csv",
                    mime="text/csv",
                )
        if st.button("ใช้ไฟล์ตัวอย่างนี้"):
            with open(sample_path, "rb") as fh:
                _ingest_bytes(fh.read(), "sample_withdrawal.csv")

    if uploaded is not None:
        _ingest_bytes(uploaded.getvalue(), uploaded.name)

    df = st.session_state.get("raw_df")
    if df is not None:
        st.success(f"อ่านไฟล์สำเร็จ: {st.session_state['uploaded_name']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("จำนวนแถว", f"{len(df):,}")
        c2.metric("จำนวนคอลัมน์", f"{len(df.columns)}")
        c3.metric("ตรวจพบคอลัมน์", ", ".join(map(str, df.columns[:6])) + ("..." if len(df.columns) > 6 else ""))
        st.subheader("ตัวอย่าง 20 แถวแรก")
        st.dataframe(df.head(20), use_container_width=True)
        st.info("ขั้นตอนถัดไป: ไปที่เมนู ‘2. ตั้งค่าคอลัมน์’")


def _ingest_bytes(file_bytes: bytes, filename: str) -> None:
    try:
        df = _read_file(file_bytes, filename)
    except Exception as exc:  # noqa: BLE001
        st.error(f"ไม่สามารถอ่านไฟล์ได้: {exc}")
        return
    st.session_state["raw_df"] = df
    st.session_state["uploaded_name"] = filename
    st.session_state["mapping"] = du.auto_detect_mapping(list(df.columns))
    st.session_state["clean_df"] = None
    st.session_state["report"] = None
    st.session_state["outliers_mask"] = None
    st.session_state["single_forecast"] = None


# ---------------------------------------------------------------------------
# Page 2: Column mapping
# ---------------------------------------------------------------------------
def page_mapping() -> None:
    st.header("2. ตั้งค่าคอลัมน์")
    df = st.session_state.get("raw_df")
    if df is None:
        st.warning("กรุณาอัปโหลดไฟล์ก่อน")
        return

    st.write(
        "ระบบจะพยายามตรวจจับคอลัมน์อัตโนมัติจากชื่อในไฟล์ แต่คุณสามารถแก้ไขเองได้ "
        "หากไฟล์ในอนาคตมีชื่อคอลัมน์ต่างไป"
    )

    cols = ["(ไม่ใช้)"] + list(df.columns)
    current = st.session_state["mapping"]

    def _select(label: str, key: str, required: bool) -> None:
        default = current.get(key)
        idx = cols.index(default) if default in cols else 0
        suffix = "  (จำเป็น)" if required else ""
        chosen = st.selectbox(label + suffix, cols, index=idx, key=f"map_{key}")
        if chosen != "(ไม่ใช้)":
            current[key] = chosen
        else:
            current.pop(key, None)

    st.subheader("คอลัมน์จำเป็น")
    c1, c2 = st.columns(2)
    with c1:
        _select("วันที่เอกสาร", "date", True)
        _select("รหัสสินค้า", "item_code", True)
    with c2:
        _select("ชื่อสินค้า", "item_name", True)
        _select("จำนวนเบิก", "quantity", True)

    st.subheader("คอลัมน์เพิ่มเติม (ไม่บังคับ)")
    c1, c2 = st.columns(2)
    with c1:
        _select("เลขที่เอกสาร", "doc_no", False)
        _select("Order No", "order_no", False)
        _select("Job No", "job_no", False)
        _select("หน่วยนับ", "unit", False)
    with c2:
        _select("ชื่อลูกค้า", "customer", False)
        _select("Serial No.", "serial_no", False)
        _select("หมายเหตุ", "remark", False)
        _select("ไฟล์ต้นทาง", "source", False)

    st.session_state["mapping"] = current
    errors = du.validate_mapping(current, df)
    if errors:
        for e in errors:
            st.error(e)
        return

    if st.button("ยืนยันและทำความสะอาดข้อมูล", type="primary"):
        try:
            clean, report = du.clean_dataframe(df, current)
        except Exception as exc:  # noqa: BLE001
            st.error(f"ทำความสะอาดข้อมูลไม่สำเร็จ: {exc}")
            return
        if clean.empty:
            st.error("ไม่มีข้อมูลที่ใช้งานได้หลังการทำความสะอาด")
            return
        mask = du.detect_outliers(clean)
        st.session_state["clean_df"] = clean
        st.session_state["report"] = report
        st.session_state["outliers_mask"] = mask
        st.session_state["single_forecast"] = None
        st.success(
            f"ทำความสะอาดข้อมูลสำเร็จ เหลือ {report.total_rows_out:,} แถว "
            f"จาก {report.total_rows_in:,} แถว"
        )

    if st.session_state.get("report") is not None:
        rpt = st.session_state["report"]
        st.subheader("สรุปผลการทำความสะอาดข้อมูล")
        c1, c2, c3 = st.columns(3)
        c1.metric("แถวเริ่มต้น", f"{rpt.total_rows_in:,}")
        c2.metric("แถวที่ใช้ได้", f"{rpt.total_rows_out:,}")
        c3.metric("Outliers", f"{int(st.session_state['outliers_mask'].sum()):,}")
        st.write(
            f"- ตัดเพราะวันที่หาย: **{rpt.dropped_missing_date:,}**\n"
            f"- ตัดเพราะไม่มีรหัส/ชื่อสินค้า: **{rpt.dropped_missing_item:,}**\n"
            f"- ตัดเพราะจำนวนหาย: **{rpt.dropped_missing_qty:,}**\n"
            f"- ตัดเพราะจำนวนเป็นศูนย์: **{rpt.dropped_zero_qty:,}**\n"
            f"- จำนวนติดลบ (เก็บไว้): **{rpt.negative_qty_rows:,}**"
        )
        for w in rpt.warnings:
            st.warning(w)


# ---------------------------------------------------------------------------
# Page 3: Overview dashboard
# ---------------------------------------------------------------------------
def page_overview() -> None:
    st.header("3. ภาพรวมข้อมูล")
    if not _require_data():
        return
    df = _active_df()
    summary = du.summarize_dataframe(df)
    rpt = st.session_state.get("report")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("จำนวนรายการเบิก", _format_number(summary["rows"]))
    c2.metric("รหัสสินค้า (ไม่ซ้ำ)", _format_number(summary["n_item_codes"]))
    c3.metric("ชื่อสินค้า (ไม่ซ้ำ)", _format_number(summary["n_item_names"]))
    c4.metric("เอกสาร (ไม่ซ้ำ)", _format_number(summary["n_docs"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ลูกค้า (ไม่ซ้ำ)", _format_number(summary["n_customers"]))
    c2.metric("งาน (ไม่ซ้ำ)", _format_number(summary["n_jobs"]))
    c3.metric("จำนวนเบิกรวม", _format_number(summary["total_qty"]))
    c4.metric("หน่วยนับ (ไม่ซ้ำ)", _format_number(summary["n_units"]))

    if summary["date_min"] is not None:
        st.write(
            f"ช่วงวันที่: **{summary['date_min'].date()} → {summary['date_max'].date()}**"
        )

    if rpt:
        invalid = (
            rpt.dropped_missing_date
            + rpt.dropped_missing_item
            + rpt.dropped_missing_qty
            + rpt.dropped_zero_qty
        )
        st.write(
            f"แถวที่ไม่ถูกต้อง/ถูกตัดออก: **{invalid:,}** | "
            f"Outliers: **{int(st.session_state['outliers_mask'].sum()):,}**"
        )

    st.subheader("ตัวอย่างข้อมูลที่สะอาดแล้ว")
    st.dataframe(df.head(50), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 4: Historical analysis
# ---------------------------------------------------------------------------
def page_history() -> None:
    st.header("4. วิเคราะห์ย้อนหลัง")
    if not _require_data():
        return
    df = _active_df()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top 10 สินค้าตามจำนวนเบิก")
        top_qty = ia.top_items_by_quantity(df, 10)
        if not top_qty.empty:
            fig = px.bar(
                top_qty,
                x="quantity", y="item_name",
                orientation="h", text="quantity",
                labels={"quantity": "จำนวนเบิก", "item_name": "ชื่อสินค้า"},
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(top_qty, use_container_width=True)
    with c2:
        st.subheader("Top 10 สินค้าตามจำนวนครั้งเบิก")
        top_freq = ia.top_items_by_frequency(df, 10)
        if not top_freq.empty:
            fig = px.bar(
                top_freq,
                x="transactions", y="item_name",
                orientation="h", text="transactions",
                labels={"transactions": "จำนวนครั้ง", "item_name": "ชื่อสินค้า"},
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(top_freq, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top 10 ลูกค้า")
        top_cust = ia.top_customers(df, 10)
        st.dataframe(top_cust, use_container_width=True)
    with c2:
        st.subheader("Top 10 งาน (Job)")
        top_job = ia.top_jobs(df, 10)
        st.dataframe(top_job, use_container_width=True)

    st.subheader("แนวโน้มการเบิกรายเดือน")
    monthly = ia.monthly_trend(df)
    if not monthly.empty:
        fig = px.line(monthly, x="month", y="quantity", markers=True,
                      labels={"month": "เดือน", "quantity": "จำนวนเบิก"})
        st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("แนวโน้มการเบิกรายปี")
        yearly = ia.yearly_trend(df)
        if not yearly.empty:
            fig = px.bar(yearly, x="year", y="quantity",
                         labels={"year": "ปี", "quantity": "จำนวนเบิก"})
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("จำนวนเบิกตามหน่วยนับ")
        by_unit = ia.quantity_by_unit(df)
        if not by_unit.empty:
            fig = px.pie(by_unit, names="unit", values="quantity", hole=0.4)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("จำนวนเอกสารต่อเดือน")
    docs = ia.documents_per_month(df)
    if not docs.empty:
        fig = px.bar(docs, x="month", y="documents",
                     labels={"month": "เดือน", "documents": "จำนวนเอกสาร"})
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 5: Single-item forecast
# ---------------------------------------------------------------------------
FREQ_OPTIONS = {"รายวัน": "daily", "รายสัปดาห์": "weekly", "รายเดือน": "monthly"}
HORIZON_OPTIONS = ["7 วัน", "14 วัน", "30 วัน", "90 วัน", "6 เดือน", "12 เดือน"]


def page_single_forecast() -> None:
    st.header("5. พยากรณ์การเบิกรายสินค้า")
    if not _require_data():
        return
    df = _active_df()

    item_codes = sorted([c for c in df["item_code"].dropna().unique().tolist() if c])
    if not item_codes:
        st.error("ไม่พบรหัสสินค้าในข้อมูล")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        chosen_code = st.selectbox("เลือกรหัสสินค้า", item_codes)
    with c2:
        freq_label = st.selectbox("ความถี่", list(FREQ_OPTIONS.keys()), index=2)
        frequency = FREQ_OPTIONS[freq_label]
    with c3:
        horizon_label = st.selectbox("ช่วงพยากรณ์", HORIZON_OPTIONS, index=2)
    with c4:
        mode_label = st.selectbox("โหมดคำนวณ", ["รวมจำนวน", "นับจำนวนครั้ง"])
        mode = "sum" if mode_label == "รวมจำนวน" else "count"

    horizon = fc.horizon_to_periods(horizon_label, frequency)

    name_match = df.loc[df["item_code"] == chosen_code, "item_name"].dropna()
    item_name = name_match.iloc[0] if len(name_match) else ""
    unit_match = df.loc[df["item_code"] == chosen_code, "unit"].dropna()
    unit_text = unit_match.iloc[0] if len(unit_match) else ""

    st.markdown(f"**สินค้า:** {chosen_code} — {item_name}  &nbsp;&nbsp;**หน่วย:** {unit_text or '-'}")

    series = fc.aggregate_item_series(df, item_code=chosen_code,
                                       frequency=frequency, mode=mode)
    if series.empty:
        st.warning("ไม่พบข้อมูลของสินค้านี้")
        return
    if len(series) < 2:
        st.warning("ข้อมูลของสินค้านี้น้อยเกินไปสำหรับการพยากรณ์")
        return

    result = fc.forecast_series(series, horizon=horizon, frequency=frequency)
    st.session_state["single_forecast"] = {
        "item_code": chosen_code, "item_name": item_name, "unit": unit_text,
        "frequency": frequency, "horizon": horizon, "mode": mode,
        "result": result,
    }

    if result.fallback_used and result.message:
        st.warning(result.message)
    st.info(f"โมเดลที่ใช้: **{result.model_name}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", _format_number(result.metrics.get("MAE")))
    c2.metric("RMSE", _format_number(result.metrics.get("RMSE")))
    c3.metric("MAPE (%)", _format_number(result.metrics.get("MAPE")))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result.history.index, y=result.history.values,
        mode="lines+markers", name="ข้อมูลจริง",
        hovertemplate="วันที่: %{x|%Y-%m-%d}<br>จำนวน: %{y:.2f}<br>ประเภท: ข้อมูลจริง<extra></extra>",
    ))
    if len(result.test_pred):
        fig.add_trace(go.Scatter(
            x=result.test_pred.index, y=result.test_pred.values,
            mode="lines+markers", name="ทดสอบโมเดล",
            line=dict(dash="dot"),
            hovertemplate="วันที่: %{x|%Y-%m-%d}<br>จำนวน: %{y:.2f}<br>ประเภท: ทดสอบ<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=result.forecast.index, y=result.forecast.values,
        mode="lines+markers", name="พยากรณ์",
        line=dict(dash="dash"),
        hovertemplate="วันที่: %{x|%Y-%m-%d}<br>จำนวน: %{y:.2f}<br>ประเภท: พยากรณ์<extra></extra>",
    ))
    if len(result.history):
        fig.add_vline(
            x=result.history.index[-1], line_dash="dot", line_color="gray",
            annotation_text="แบ่งช่วงพยากรณ์", annotation_position="top",
        )
    fig.update_layout(
        title=f"พยากรณ์การเบิก — {chosen_code} ({fc.FREQ_LABEL_TH[frequency]})",
        xaxis_title="วันที่", yaxis_title="จำนวนเบิก",
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("ตารางพยากรณ์")
    fc_df = pd.DataFrame({"วันที่": result.forecast.index,
                          "จำนวนพยากรณ์": result.forecast.values}).round(2)
    st.dataframe(fc_df, use_container_width=True)

    st.subheader("คำแนะนำสต็อก")
    rec = ia.build_stock_recommendation(result.history, result.forecast)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ค่าเฉลี่ยการใช้งาน", _format_number(rec["historical_avg"]))
    c2.metric("ส่วนเบี่ยงเบนมาตรฐาน", _format_number(rec["historical_std"]))
    c3.metric("Safety Stock", _format_number(rec["safety_stock"]))
    c4.metric("Reorder Point", _format_number(rec["reorder_point"]))
    st.metric("ความเสี่ยงขาดสต็อก", rec["risk"])


# ---------------------------------------------------------------------------
# Page 6: Multi-item forecast
# ---------------------------------------------------------------------------
def page_multi_forecast() -> None:
    st.header("6. พยากรณ์หลายรายการ")
    if not _require_data():
        return
    df = _active_df()

    c1, c2, c3 = st.columns(3)
    with c1:
        top_n = st.selectbox("จำนวนสินค้า (Top N)", [10, 20, 50], index=0)
    with c2:
        freq_label = st.selectbox("ความถี่", list(FREQ_OPTIONS.keys()), index=2,
                                   key="multi_freq")
        frequency = FREQ_OPTIONS[freq_label]
    with c3:
        horizon_label = st.selectbox("ช่วงพยากรณ์", HORIZON_OPTIONS, index=2,
                                      key="multi_horizon")
    horizon = fc.horizon_to_periods(horizon_label, frequency)

    if not st.button("เริ่มพยากรณ์", type="primary"):
        st.info("เลือกค่าตามต้องการแล้วกดปุ่ม ‘เริ่มพยากรณ์’")
        return

    top_items = ia.top_items_by_quantity(df, top_n)
    if top_items.empty:
        st.error("ไม่มีข้อมูลสินค้าให้พยากรณ์")
        return

    rows = []
    progress = st.progress(0.0, text="กำลังพยากรณ์...")
    n = len(top_items)
    for i, item in enumerate(top_items.itertuples(index=False)):
        series = fc.aggregate_item_series(
            df, item_code=item.item_code, frequency=frequency, mode="sum",
        )
        if series.empty:
            continue
        result = fc.forecast_series(series, horizon=horizon, frequency=frequency)
        rec = ia.build_stock_recommendation(result.history, result.forecast)
        unit_match = df.loc[df["item_code"] == item.item_code, "unit"].dropna()
        unit_text = unit_match.iloc[0] if len(unit_match) else ""
        rows.append({
            "รหัสสินค้า": item.item_code,
            "ชื่อสินค้า": item.item_name,
            "หน่วย": unit_text,
            "เบิกล่าสุด": round(rec["latest"], 2),
            "ค่าเฉลี่ยย้อนหลัง": round(rec["historical_avg"], 2),
            "พยากรณ์รวม": round(rec["forecast_total"], 2),
            "Safety Stock": round(rec["safety_stock"], 2),
            "Reorder Point": round(rec["reorder_point"], 2),
            "ความเสี่ยง": rec["risk"],
            "โมเดล": result.model_name,
            "MAE": round(result.metrics.get("MAE", float("nan")), 2),
            "RMSE": round(result.metrics.get("RMSE", float("nan")), 2),
            "MAPE": round(result.metrics.get("MAPE", float("nan")), 2),
        })
        progress.progress((i + 1) / n, text=f"พยากรณ์ {i + 1}/{n}")
    progress.empty()

    table = pd.DataFrame(rows)
    st.session_state["multi_forecast_table"] = table
    st.dataframe(table, use_container_width=True)

    if not table.empty:
        st.download_button(
            "ดาวน์โหลดผลลัพธ์ (Excel)",
            data=rep.multi_item_forecast_to_excel(table),
            file_name="multi_item_forecast.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# Page 7: Stock recommendation summary
# ---------------------------------------------------------------------------
def page_stock_recommendation() -> None:
    st.header("7. แนะนำการเตรียมสต็อก")
    table = st.session_state.get("multi_forecast_table")
    if table is None or table.empty:
        st.warning(
            "ยังไม่มีผลพยากรณ์หลายรายการ กรุณาไปที่เมนู ‘6. พยากรณ์หลายรายการ’ "
            "แล้วเริ่มพยากรณ์ก่อน"
        )
        return

    st.subheader("สินค้าที่ควรเตรียม (เรียงตาม Reorder Point)")
    prep = table.sort_values("Reorder Point", ascending=False).head(20)
    st.dataframe(prep, use_container_width=True)

    st.subheader("สินค้าความเสี่ยงสูง")
    high = table[table["ความเสี่ยง"] == "สูง"]
    st.dataframe(high, use_container_width=True)

    st.subheader("สินค้าที่แนวโน้มการเบิกเพิ่มขึ้น")
    rising = table[table["พยากรณ์รวม"] > table["ค่าเฉลี่ยย้อนหลัง"]]
    st.dataframe(rising, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 8: Export
# ---------------------------------------------------------------------------
def page_export() -> None:
    st.header("8. ดาวน์โหลดรายงาน")
    if not _require_data():
        return
    df = _active_df()

    st.subheader("รายงานสรุป (Excel)")
    summary = du.summarize_dataframe(df)
    summary_friendly: Dict[str, object] = {
        "จำนวนรายการ": summary["rows"],
        "วันที่เริ่มต้น": str(summary["date_min"].date()) if summary["date_min"] is not None else "-",
        "วันที่สิ้นสุด": str(summary["date_max"].date()) if summary["date_max"] is not None else "-",
        "รหัสสินค้า (ไม่ซ้ำ)": summary["n_item_codes"],
        "ชื่อสินค้า (ไม่ซ้ำ)": summary["n_item_names"],
        "เอกสาร (ไม่ซ้ำ)": summary["n_docs"],
        "ลูกค้า (ไม่ซ้ำ)": summary["n_customers"],
        "งาน (ไม่ซ้ำ)": summary["n_jobs"],
        "จำนวนเบิกรวม": summary["total_qty"],
        "หน่วยนับ (ไม่ซ้ำ)": summary["n_units"],
    }
    st.download_button(
        "ดาวน์โหลดสรุป Dashboard (Excel)",
        data=rep.dashboard_summary_to_excel(
            summary_friendly,
            ia.top_items_by_quantity(df, 10),
            ia.top_items_by_frequency(df, 10),
            ia.top_customers(df, 10),
            ia.top_jobs(df, 10),
            ia.monthly_trend(df),
        ),
        file_name="dashboard_summary.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("ผลพยากรณ์รายสินค้า")
    sf = st.session_state.get("single_forecast")
    if sf is None:
        st.info("ยังไม่มีผลพยากรณ์รายสินค้า กรุณาทำที่เมนู ‘5. พยากรณ์รายสินค้า’")
    else:
        result = sf["result"]
        fc_df = pd.DataFrame({
            "วันที่": result.forecast.index,
            "จำนวนพยากรณ์": result.forecast.values,
        }).round(2)
        history_df = pd.DataFrame({
            "วันที่": result.history.index,
            "จำนวน": result.history.values,
        }).round(2)
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "ดาวน์โหลดพยากรณ์ (CSV)",
                data=rep.forecast_to_csv_bytes(fc_df),
                file_name=f"forecast_{sf['item_code']}.csv",
                mime="text/csv",
            )
        with c2:
            st.download_button(
                "ดาวน์โหลดพยากรณ์ (Excel)",
                data=rep.forecast_to_excel_bytes(
                    history_df, fc_df, result.metrics, result.model_name,
                ),
                file_name=f"forecast_{sf['item_code']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    st.subheader("พยากรณ์หลายรายการ")
    table = st.session_state.get("multi_forecast_table")
    if table is None or table.empty:
        st.info("ยังไม่มีผลพยากรณ์หลายรายการ กรุณาทำที่เมนู ‘6. พยากรณ์หลายรายการ’")
    else:
        st.download_button(
            "ดาวน์โหลดพยากรณ์หลายรายการ (Excel)",
            data=rep.multi_item_forecast_to_excel(table),
            file_name="multi_item_forecast.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
ROUTES = {
    PAGES[0]: page_upload,
    PAGES[1]: page_mapping,
    PAGES[2]: page_overview,
    PAGES[3]: page_history,
    PAGES[4]: page_single_forecast,
    PAGES[5]: page_multi_forecast,
    PAGES[6]: page_stock_recommendation,
    PAGES[7]: page_export,
}
ROUTES[page]()
