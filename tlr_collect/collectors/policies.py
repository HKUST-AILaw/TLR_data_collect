from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from tlr_collect.config import (
    DATE_END,
    DATE_START,
    DPA_API_BASE,
    DPA_API_KEY,
    DPA_LEGAL_AI_QUERY,
    RAW_DIR,
    STAGING_DIR,
)
from tlr_collect.consolidate_policies import consolidate_dpa_events
from tlr_collect.io_utils import apply_row_limit, ensure_columns, read_table, staging_path, write_table

logger = logging.getLogger(__name__)

_DPA_EVENTS_URL = f"{DPA_API_BASE.rstrip('/')}/dpa/events/"
_MAX_PAGE_SIZE = 1000


def _join_names(items: list[dict[str, Any]], key: str = "name") -> str:
    return "; ".join(str(item[key]) for item in items if item.get(key))


def _official_url(item: dict[str, Any]) -> str:
    for source in item.get("sources") or []:
        url = (source.get("url") or "").strip()
        if url:
            return url
    return ""


def _summary_text(item: dict[str, Any]) -> str:
    description = (item.get("description") or "").strip()
    if description:
        return description
    parts = [item.get("policy_area") or "", item.get("policy_instrument") or ""]
    return " — ".join(p for p in parts if p)


def _map_dpa_event(
    item: dict[str, Any],
    *,
    publication_date: str = "",
    effective_date: str = "",
    title: str = "",
    policy_status: str = "",
) -> dict[str, Any]:
    implementers = item.get("implementers") or []
    implementer_groups = item.get("implementer_groups") or []
    jurisdiction = _join_names(implementers)
    issuing_body = _join_names(implementer_groups) or jurisdiction
    pub_date = (publication_date or item.get("date") or "")[:10]
    eff_date = (effective_date or "")[:10]
    dpa_url = (item.get("intervention_url") or item.get("url") or "").strip()
    official = _official_url(item)
    summary = _summary_text(item)
    display_title = title or item.get("intervention_title") or item.get("title") or ""

    return {
        "title": display_title,
        "original_title": item.get("intervention_title") or item.get("title") or "",
        "country_or_region": jurisdiction,
        "issuing_body": issuing_body,
        "publication_date": pub_date,
        "effective_date": eff_date,
        "policy_status": policy_status or item.get("status") or "",
        "instrument_type": item.get("policy_instrument") or "",
        "binding": "",
        "regulated_actor": _join_names(item.get("economic_activities") or []),
        "legal_ai_scope": "",
        "main_requirements": summary,
        "tlr_focus": "",
        "official_url": official or dpa_url,
        "secondary_source": "Digital Policy Alert",
        "summary": summary,
        "verification_status": "partially verified" if official else "needs official source",
    }


def _map_consolidated_intervention(merged: dict[str, Any]) -> dict[str, Any]:
    primary = merged["primary_event"]
    return _map_dpa_event(
        primary,
        publication_date=merged.get("publication_date") or "",
        effective_date=merged.get("effective_date") or "",
        title=merged.get("intervention_title") or "",
        policy_status=merged.get("policy_status") or "",
    )


def _fetch_dpa_page(offset: int, limit: int) -> list[dict[str, Any]]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"APIKey {DPA_API_KEY}",
    }
    body = {
        "limit": limit,
        "offset": offset,
        "sorting": "-publication_date,-id",
        "request_data": {
            "publication_date": [DATE_START, DATE_END],
            "query": DPA_LEGAL_AI_QUERY,
        },
    }
    for attempt in range(3):
        try:
            resp = requests.post(_DPA_EVENTS_URL, headers=headers, json=body, timeout=60)
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.RequestException as exc:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    else:
        return []
    if not isinstance(payload, list):
        logger.warning("Unexpected DPA response type: %s", type(payload).__name__)
        return []
    return payload


def fetch_dpa_policies(max_total: int = 1000) -> list[dict[str, Any]]:
    if not DPA_API_KEY:
        logger.info("DPA_API_KEY not set — skipping DPA API fetch")
        return []

    rows: list[dict[str, Any]] = []
    offset = 0

    try:
        while len(rows) < max_total:
            page_size = min(_MAX_PAGE_SIZE, max_total - len(rows))
            items = _fetch_dpa_page(offset=offset, limit=page_size)
            if not items:
                break

            rows.extend(items)
            offset += len(items)
            if len(items) < page_size:
                break

    except requests.RequestException as exc:
        logger.warning("DPA API request failed: %s", exc)
        if not rows:
            return rows
        logger.info("Returning %d policy events fetched before the error", len(rows))

    logger.info("Fetched %d policy events from DPA API", len(rows))
    return rows


def _write_dropped_interventions(dropped: list[dict[str, Any]]) -> None:
    if not dropped:
        return

    records = []
    for item in dropped:
        primary = item.get("primary_event") or {}
        records.append(
            {
                "intervention_id": item.get("intervention_id"),
                "intervention_title": item.get("intervention_title"),
                "publication_date": item.get("publication_date"),
                "effective_date": item.get("effective_date"),
                "timeline_event_ids": ";".join(str(x) for x in item.get("timeline_event_ids") or []),
                "exclude_reason": item.get("_exclude_reason", "outside_2026_h1"),
                "latest_event_title": primary.get("title"),
                "intervention_url": primary.get("intervention_url") or primary.get("url"),
            }
        )

    out = STAGING_DIR / "04_policies_out_of_range.csv"
    write_table(pd.DataFrame(records), out, also_csv=True)
    logger.info("Wrote %d out-of-range interventions to %s", len(records), out)


def import_manual_csv(path: Path) -> pd.DataFrame:
    df = read_table(path)
    return ensure_columns(df, "policies")


def _manual_in_2026_h1(row: dict[str, Any]) -> bool:
    for field in ("publication_date", "effective_date"):
        value = str(row.get(field) or "")[:10]
        if value and DATE_START <= value <= DATE_END:
            return True
    return False


def collect_policies(
    manual_csv: Path | None = None,
    *,
    expand_timelines: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    max_total = limit if limit is not None else 1000
    raw_events = fetch_dpa_policies(max_total=max_total)
    kept, dropped = consolidate_dpa_events(raw_events, expand_timelines=expand_timelines)
    rows: list[dict[str, Any]] = [_map_consolidated_intervention(item) for item in kept]
    _write_dropped_interventions(dropped)

    manual_rows: list[dict[str, Any]] = []
    if manual_csv and Path(manual_csv).exists():
        manual_rows.extend(import_manual_csv(manual_csv).to_dict(orient="records"))

    manual_dir = RAW_DIR / "policies"
    if manual_dir.exists():
        for f in sorted(manual_dir.glob("*.csv")) + sorted(manual_dir.glob("*.xlsx")):
            try:
                extra = import_manual_csv(f)
                manual_rows.extend(extra.to_dict(orient="records"))
            except Exception as exc:
                logger.warning("Skip %s: %s", f, exc)

    if manual_rows:
        before = len(manual_rows)
        manual_rows = [row for row in manual_rows if _manual_in_2026_h1(row)]
        logger.info("Manual policies: kept %d/%d within %s–%s", len(manual_rows), before, DATE_START, DATE_END)
        rows.extend(manual_rows)

    df = pd.DataFrame(rows) if rows else ensure_columns(pd.DataFrame(), "policies")
    df = ensure_columns(df, "policies")
    df = apply_row_limit(df, limit, label="policies")
    write_table(df, staging_path("policies"))
    logger.info("Wrote %d consolidated policy candidates", len(df))
    return df
