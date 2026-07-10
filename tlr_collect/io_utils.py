from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

from tlr_collect.config import FINAL_DIR, STAGING_DIR
from tlr_collect.fields import DATASETS, ID_PREFIX


def empty_frame(dataset: str) -> pd.DataFrame:
    return pd.DataFrame(columns=DATASETS[dataset])


def assign_ids(df: pd.DataFrame, dataset: str, id_col: str | None = None) -> pd.DataFrame:
    """Assign sequential IDs (EVT001, PAP001, …) to rows missing an ID."""
    prefix = ID_PREFIX[dataset]
    col = id_col or f"{dataset[:-1]}_id" if dataset.endswith("s") else "id"
    if dataset == "events":
        col = "event_id"
    elif dataset == "products":
        col = "product_id"
    elif dataset == "publications":
        col = "paper_id"
    elif dataset == "policies":
        col = "policy_id"

    out = df.copy()
    if col not in out.columns:
        out[col] = ""

    for i, idx in enumerate(out.index, start=1):
        val = out.at[idx, col]
        if pd.isna(val) or str(val).strip() == "":
            out.at[idx, col] = f"{prefix}{i:03d}"
    return out


def read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1")


def write_table(df: pd.DataFrame, path: Path, also_csv: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = path.with_suffix(".csv") if path.suffix.lower() in {".xlsx", ".xls"} else path
    xlsx_path = path.with_suffix(".xlsx") if path.suffix.lower() == ".csv" else path

    try:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    except PermissionError:
        fallback = csv_path.with_name(f"{csv_path.stem}_new{csv_path.suffix}")
        df.to_csv(fallback, index=False, encoding="utf-8-sig")
        logger.warning("Could not write %s (file may be open). Wrote %s instead", csv_path, fallback)
        csv_path = fallback

    if not also_csv:
        return

    excel_target = xlsx_path if path.suffix.lower() in {".xlsx", ".xls"} else xlsx_path
    try:
        df.to_excel(excel_target, index=False)
    except PermissionError:
        logger.warning(
            "Could not write %s (file may be open). CSV saved to %s",
            excel_target,
            csv_path,
        )


def staging_path(dataset: str, name: str = "candidates") -> Path:
    num = {"events": "01", "products": "02", "publications": "03", "policies": "04"}[dataset]
    return STAGING_DIR / f"{num}_{dataset}_{name}.xlsx"


def resolve_staging_csv_path(dataset: str, name: str = "candidates") -> Path:
    """Return the staging CSV path used for read/write (prefers *_new.csv when newer)."""
    base = staging_path(dataset, name=name).with_suffix(".csv")
    fallback = base.with_name(f"{base.stem}_new{base.suffix}")
    if fallback.exists() and (not base.exists() or fallback.stat().st_mtime >= base.stat().st_mtime):
        return fallback
    return base


def read_staging_table(dataset: str, name: str = "candidates") -> pd.DataFrame:
    """Read staging CSV, preferring the newest file if a *_new.csv fallback exists."""
    return read_table(resolve_staging_csv_path(dataset, name=name))


FINAL_BASENAMES = {
    "events": "01_events",
    "products": "02_legal_ai_products",
    "publications": "03_publications",
    "policies": "04_policies",
}


def final_path(dataset: str) -> Path:
    """Default final table path (.xlsx; paired .csv written by write_table)."""
    return FINAL_DIR / f"{FINAL_BASENAMES[dataset]}.xlsx"


def resolve_final_path(dataset: str) -> Path:
    """Return existing final table (.xlsx or .csv) for reading."""
    base = FINAL_DIR / FINAL_BASENAMES[dataset]
    xlsx = base.with_suffix(".xlsx")
    csv = base.with_suffix(".csv")
    if xlsx.exists():
        return xlsx
    if csv.exists():
        return csv
    return xlsx


def _blank_if_missing(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return value


def apply_row_limit(df: pd.DataFrame, limit: int | None, *, label: str = "rows") -> pd.DataFrame:
    """Keep the first N rows after collection (for smoke tests)."""
    if limit is None or limit <= 0 or df.empty or len(df) <= limit:
        return df
    out = df.head(limit).copy()
    logger.info("Collect limit: kept first %d / %d %s", len(out), len(df), label)
    return out


def ensure_columns(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    cols = DATASETS[dataset]
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = ""
        else:
            # CSV empty cells become NaN/float64; coerce back to object strings.
            out[c] = out[c].map(_blank_if_missing).astype("object")
    return out[cols + [c for c in out.columns if c not in cols]]
