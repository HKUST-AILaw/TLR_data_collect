from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from tlr_collect.config import RAW_DIR
from tlr_collect.io_utils import apply_row_limit, ensure_columns, read_table, staging_path, write_table

logger = logging.getLogger(__name__)

# Seed list for manual follow-up (CodeX / LawNext have no public API)
SEED_PRODUCTS = [
    {"product_name": "Harvey", "company": "Harvey AI", "official_url": "https://www.harvey.ai/"},
    {"product_name": "Lexis+ AI", "company": "LexisNexis", "official_url": "https://www.lexisnexis.com/en-us/products/lexis-plus-ai.page"},
    {"product_name": "CoCounsel", "company": "Thomson Reuters", "official_url": "https://legal.thomsonreuters.com/en/products/cocounsel"},
    {"product_name": "Vincent AI", "company": "vLex", "official_url": "https://vlex.com/vincent-ai"},
    {"product_name": "Spellbook", "company": "Spellbook", "official_url": "https://www.spellbook.legal/"},
]


def collect_products(manual_csv: Path | None = None, *, limit: int | None = None) -> pd.DataFrame:
    """Products mostly require manual verification — merge seeds + any CSV in data/raw/products/."""
    rows: list[dict] = []

    for seed in SEED_PRODUCTS:
        rows.append(
            {
                **seed,
                "launch_date": "",
                "release_type": "",
                "headquarters_country": "",
                "headquarters_city": "",
                "deployment_country": "",
                "target_jurisdiction": "",
                "product_type": "",
                "legal_tasks": "",
                "technical_method": "",
                "underlying_model": "",
                "source_url": "",
                "summary": "",
                "verification_status": "",
            }
        )

    if manual_csv and Path(manual_csv).exists():
        manual = read_table(manual_csv)
        rows.extend(manual.to_dict(orient="records"))

    products_dir = RAW_DIR / "products"
    if products_dir.exists():
        for f in sorted(products_dir.glob("*.csv")) + sorted(products_dir.glob("*.xlsx")):
            try:
                extra = read_table(f)
                rows.extend(extra.to_dict(orient="records"))
            except Exception as exc:
                logger.warning("Skip %s: %s", f, exc)

    df = pd.DataFrame(rows) if rows else ensure_columns(pd.DataFrame(), "products")
    df = ensure_columns(df, "products")
    df = apply_row_limit(df, limit, label="products")
    write_table(df, staging_path("products"))
    logger.info("Wrote %d product rows (seeds + manual; verify launch_date manually)", len(df))
    return df
