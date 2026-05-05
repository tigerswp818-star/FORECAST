"""Data loading, cleaning, and validation utilities for withdrawal records."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Default Thai column names from the sample file.
DEFAULT_COLUMN_MAPPING: Dict[str, str] = {
    "date": "วันที่เอกสาร",
    "doc_no": "เลขที่เอกสาร",
    "order_no": "Order No",
    "job_no": "Job No",
    "item_code": "รหัสสินค้า",
    "item_name": "ชื่อ-สินค้า",
    "quantity": "จำนวน",
    "unit": "หน่วย",
    "customer": "ชื่อลูกค้า",
    "serial_no": "Serial No.",
    "remark": "หมายเหตุ",
    "source": "Source.Name",
}

REQUIRED_KEYS = ["date", "item_code", "item_name", "quantity"]
OPTIONAL_KEYS = [
    "doc_no", "order_no", "job_no", "unit",
    "customer", "serial_no", "remark", "source",
]


@dataclass
class CleaningReport:
    total_rows_in: int = 0
    total_rows_out: int = 0
    dropped_missing_date: int = 0
    dropped_missing_item: int = 0
    dropped_missing_qty: int = 0
    dropped_zero_qty: int = 0
    negative_qty_rows: int = 0
    outlier_rows: int = 0
    warnings: List[str] = field(default_factory=list)


def read_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read uploaded CSV/Excel content into a DataFrame.

    Supports .csv, .xlsx, .xls. Tries utf-8-sig then falls back to cp874/tis-620.
    """
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes))
    encodings = ["utf-8-sig", "utf-8", "cp874", "tis-620", "latin-1"]
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise ValueError(f"ไม่สามารถอ่านไฟล์ได้: {last_err}")


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and non-breaking spaces from column headers."""
    df = df.copy()
    df.columns = [
        str(c).replace(" ", " ").replace("﻿", "").strip()
        for c in df.columns
    ]
    return df


def auto_detect_mapping(columns: List[str]) -> Dict[str, str]:
    """Best-effort matching of internal keys to actual columns in the file."""
    cols = list(columns)
    lower = {c.lower(): c for c in cols}
    mapping: Dict[str, str] = {}

    candidates = {
        "date": ["วันที่เอกสาร", "วันที่", "date", "doc date", "document date"],
        "doc_no": ["เลขที่เอกสาร", "เลขที่", "doc no", "document no"],
        "order_no": ["order no", "order_no", "ordernumber", "order"],
        "job_no": ["job no", "job_no", "job"],
        "item_code": ["รหัสสินค้า", "item code", "sku", "code"],
        "item_name": ["ชื่อ-สินค้า", "ชื่อสินค้า", "item name", "name"],
        "quantity": ["จำนวน", "quantity", "qty"],
        "unit": ["หน่วย", "unit"],
        "customer": ["ชื่อลูกค้า", "ลูกค้า", "customer"],
        "serial_no": ["serial no.", "serial no", "serial", "sn"],
        "remark": ["หมายเหตุ", "remark", "note"],
        "source": ["source.name", "source", "filename"],
    }

    for key, opts in candidates.items():
        for opt in opts:
            if opt in cols:
                mapping[key] = opt
                break
            if opt.lower() in lower:
                mapping[key] = lower[opt.lower()]
                break
    return mapping


def validate_mapping(mapping: Dict[str, str], df: pd.DataFrame) -> List[str]:
    """Return list of error messages (Thai) for invalid mappings."""
    errors: List[str] = []
    cols = set(df.columns)
    for key in REQUIRED_KEYS:
        col = mapping.get(key)
        if not col:
            errors.append(f"ไม่ได้ระบุคอลัมน์สำหรับ: {_thai_label(key)}")
        elif col not in cols:
            errors.append(
                f"ไม่พบคอลัมน์ '{col}' ในไฟล์ (สำหรับ {_thai_label(key)})"
            )
    return errors


def _thai_label(key: str) -> str:
    return {
        "date": "วันที่เอกสาร",
        "doc_no": "เลขที่เอกสาร",
        "order_no": "Order No",
        "job_no": "Job No",
        "item_code": "รหัสสินค้า",
        "item_name": "ชื่อสินค้า",
        "quantity": "จำนวนเบิก",
        "unit": "หน่วยนับ",
        "customer": "ลูกค้า",
        "serial_no": "Serial No.",
        "remark": "หมายเหตุ",
        "source": "ไฟล์ต้นทาง",
    }.get(key, key)


def _convert_excel_serial(val) -> Optional[pd.Timestamp]:
    """Convert an Excel serial date number to a Timestamp."""
    try:
        n = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(n):
        return None
    # Reasonable range: 1900-01-01 ≈ 1, 2099-12-31 ≈ 73050
    if n < 59 or n > 80000:
        return None
    # Excel's epoch with the 1900 leap-year bug
    return pd.Timestamp("1899-12-30") + pd.to_timedelta(int(n), unit="D")


def parse_date_series(s: pd.Series) -> pd.Series:
    """Parse a series of mixed dates: strings, datetimes, Excel serials."""
    out = pd.to_datetime(s, errors="coerce", dayfirst=False)
    # Try dayfirst for the still-NaT entries (e.g. 01/02/2024 == 1 Feb).
    mask = out.isna() & s.notna()
    if mask.any():
        retry = pd.to_datetime(s[mask], errors="coerce", dayfirst=True)
        out.loc[mask] = retry
    # Excel serials for whatever remains.
    mask = out.isna() & s.notna()
    if mask.any():
        serials = s[mask].apply(_convert_excel_serial)
        out.loc[mask] = serials
    return out


def _clean_text(s: pd.Series) -> pd.Series:
    return (
        s.astype("string")
        .str.replace(" ", " ", regex=False)
        .str.replace("﻿", "", regex=False)
        .str.strip()
    )


def clean_dataframe(
    df: pd.DataFrame,
    mapping: Dict[str, str],
) -> Tuple[pd.DataFrame, CleaningReport]:
    """Apply cleaning rules and return cleaned DataFrame plus a report.

    The output DataFrame uses internal canonical column names (the keys of
    ``mapping``), which makes downstream code easier to write.
    """
    report = CleaningReport(total_rows_in=len(df))
    df = clean_column_names(df)

    rename = {v: k for k, v in mapping.items() if v in df.columns}
    work = df.rename(columns=rename).copy()

    # Make sure all expected keys exist as columns to simplify downstream code.
    for key in REQUIRED_KEYS + OPTIONAL_KEYS:
        if key not in work.columns:
            work[key] = pd.NA

    # Date conversion.
    work["date"] = parse_date_series(work["date"])

    # Quantity to numeric.
    qty_raw = work["quantity"]
    if qty_raw.dtype == object:
        qty_raw = qty_raw.astype("string").str.replace(",", "", regex=False).str.strip()
    work["quantity"] = pd.to_numeric(qty_raw, errors="coerce")

    # Clean text fields.
    for col in ["item_code", "item_name", "customer", "unit", "job_no",
                "doc_no", "order_no", "serial_no", "remark", "source"]:
        if col in work.columns:
            work[col] = _clean_text(work[col])

    # Drop rules.
    before = len(work)
    work = work[work["date"].notna()]
    report.dropped_missing_date = before - len(work)

    before = len(work)
    work = work[~(work["item_code"].isna() & work["item_name"].isna())]
    report.dropped_missing_item = before - len(work)

    before = len(work)
    work = work[work["quantity"].notna()]
    report.dropped_missing_qty = before - len(work)

    before = len(work)
    work = work[work["quantity"] != 0]
    report.dropped_zero_qty = before - len(work)

    report.negative_qty_rows = int((work["quantity"] < 0).sum())
    if report.negative_qty_rows:
        report.warnings.append(
            f"พบรายการที่จำนวนติดลบ {report.negative_qty_rows} รายการ "
            "(อาจเป็นการคืนสินค้าหรือการแก้ไข)"
        )

    work = work.sort_values("date").reset_index(drop=True)
    report.total_rows_out = len(work)
    return work, report


def detect_outliers(
    df: pd.DataFrame,
    qty_col: str = "quantity",
    method: str = "p99_median",
) -> pd.Series:
    """Boolean Series flagging outlier rows in ``qty_col``.

    ``p99_median``: a row is an outlier when its absolute quantity is greater
    than max(percentile_99, 5 * median). Robust to skewed inventory data.
    """
    qty = df[qty_col].astype(float).abs()
    if qty.empty:
        return pd.Series([], dtype=bool, index=df.index)
    p99 = np.nanpercentile(qty, 99)
    med = np.nanmedian(qty)
    threshold = max(p99, 5.0 * (med if med > 0 else 1.0))
    flag = qty > threshold
    return flag


def summarize_dataframe(df: pd.DataFrame) -> Dict[str, object]:
    """Compute the headline metrics shown on the overview dashboard."""
    if df.empty:
        return {
            "rows": 0, "date_min": None, "date_max": None,
            "n_item_codes": 0, "n_item_names": 0, "n_docs": 0,
            "n_customers": 0, "n_jobs": 0, "total_qty": 0.0,
            "n_units": 0,
        }
    return {
        "rows": int(len(df)),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "n_item_codes": int(df["item_code"].nunique(dropna=True)),
        "n_item_names": int(df["item_name"].nunique(dropna=True)),
        "n_docs": int(df["doc_no"].nunique(dropna=True)),
        "n_customers": int(df["customer"].nunique(dropna=True)),
        "n_jobs": int(df["job_no"].nunique(dropna=True)),
        "total_qty": float(df["quantity"].sum()),
        "n_units": int(df["unit"].nunique(dropna=True)),
    }
