from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from tlr_collect.dedupe import dedupe_by_columns, dedupe_publications
from tlr_collect.fields import DATASETS
from tlr_collect.io_utils import (
    assign_ids,
    ensure_columns,
    final_path,
    read_staging_table,
    read_table,
    staging_path,
    write_table,
)

logger = logging.getLogger(__name__)


def _read_staging(dataset: str) -> pd.DataFrame:
    ready = staging_path(dataset, name="ready")
    ready_csv = ready.with_suffix(".csv")
    if ready_csv.exists():
        logger.info("Using normalized staging: %s", ready_csv.name)
        return ensure_columns(read_table(ready_csv), dataset)

    path = staging_path(dataset)
    if not path.exists() and not path.with_suffix(".csv").exists():
        return ensure_columns(pd.DataFrame(), dataset)
    return ensure_columns(read_staging_table(dataset, name="candidates"), dataset)


def export_dataset(dataset: str, dedupe: bool = True) -> Path:
    df = _read_staging(dataset)

    if dedupe and not df.empty:
        if dataset == "publications":
            df = dedupe_publications(df)
        elif dataset == "events":
            df = dedupe_by_columns(df, ["date", "title"], title_col="title")
        elif dataset == "products":
            df = dedupe_by_columns(df, ["product_name", "company"])
        elif dataset == "policies":
            df = dedupe_by_columns(df, ["country_or_region", "title"], title_col="title")

    df = assign_ids(df, dataset)
    df = ensure_columns(df, dataset)

    out = final_path(dataset)
    write_table(df, out)
    logger.info("Exported %d rows to %s", len(df), out)
    return out


def export_all(dedupe: bool = True) -> dict[str, Path]:
    return {name: export_dataset(name, dedupe=dedupe) for name in DATASETS}


def init_templates() -> dict[str, Path]:
    paths = {}
    for dataset in DATASETS:
        df = ensure_columns(pd.DataFrame(), dataset)
        p = staging_path(dataset, "template")
        write_table(df, p)
        paths[dataset] = p
        logger.info("Created template %s", p)
    return paths
