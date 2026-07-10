from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from tlr_collect.config import DPA_AUTH_TOKEN
from tlr_collect.io_utils import ensure_columns, read_staging_table, resolve_staging_csv_path, staging_path, write_table
from tlr_collect.llm.extract import LLM_TIMEOUT_SECONDS, extract_fields_sync
from tlr_collect.policy_dates import (
    format_timeline_for_llm,
    needs_llm_date_review,
    pick_dates_from_timeline,
)
from tlr_collect.scrape_dpa import (
    intervention_url_from_row,
    pick_description,
    pick_official_source_url,
    scrape_intervention_timeline,
)

logger = logging.getLogger(__name__)

SCRAPE_CACHE_NAME = "04_policies_scrape_cache.json"


def scrape_cache_path() -> Path:
    return staging_path("policies").with_name(SCRAPE_CACHE_NAME)


def load_scrape_cache() -> dict[str, Any]:
    path = scrape_cache_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read scrape cache %s: %s", path, exc)
        return {}


def save_scrape_cache(cache: dict[str, Any]) -> None:
    path = scrape_cache_path()
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_placeholder_summary(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return True
    # Initial collect-policies stub: "Data governance — Cybersecurity regulation"
    if len(text) <= 120 and " — " in text:
        return True
    # Prior scrape without DPA_AUTH_TOKEN: ~250-char DPA public preview ending with …
    if len(text) <= 300 and (text.endswith("…") or text.endswith("...")):
        return True
    return False


def _resolve_dates_with_llm(
    row: pd.Series,
    events: list[dict[str, Any]],
    *,
    client: httpx.Client,
) -> dict[str, str]:
    title = str(row.get("title") or row.get("original_title") or "")
    timeline_text = format_timeline_for_llm(events)
    payload = "\n".join(
        [
            f"Title: {row.get('title', '')}",
            f"Intervention: {row.get('original_title', '')}",
            f"Current publication_date: {row.get('publication_date', '')}",
            f"Current effective_date: {row.get('effective_date', '')}",
            f"Current status: {row.get('policy_status', '')}",
            "Timeline (date | action_type | status — description):",
            timeline_text or "(empty)",
            "",
            "TLR needs publication_date = propose/adopt/sign/file/rule date; "
            "effective_date = entry into force only (empty if none).",
        ]
    )
    try:
        result = extract_fields_sync(
            "policies",
            payload,
            title=title,
            task="dates",
            client=client,
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("LLM date review failed for %s: %s", title[:80], exc)
        return {}

    out: dict[str, str] = {}
    for field in ("publication_date", "effective_date", "policy_status"):
        value = str(result.get(field) or "").strip()
        if not value:
            continue
        if "date" in field:
            value = value[:10]
        out[field] = value
    return out


def _apply_scrape_to_row(
    row: pd.Series,
    events: list[dict[str, Any]],
    *,
    use_llm_dates: bool,
    llm_client: httpx.Client | None,
) -> pd.Series:
    out = row.copy()
    dpa_page = str(row.get("official_url") or "").strip()

    dates = pick_dates_from_timeline(events)
    if use_llm_dates and llm_client and needs_llm_date_review(
        dates["publication_date"], dates["effective_date"], events
    ):
        llm_dates = _resolve_dates_with_llm(out, events, client=llm_client)
        dates.update({k: v for k, v in llm_dates.items() if v})

    if dates.get("publication_date"):
        out["publication_date"] = dates["publication_date"]
    out["effective_date"] = dates.get("effective_date", "")
    if dates.get("policy_status"):
        out["policy_status"] = dates["policy_status"]

    pub_date = str(out.get("publication_date") or "")
    official_source = pick_official_source_url(events, publication_date=pub_date)
    if official_source:
        if dpa_page:
            out["secondary_source"] = f"Digital Policy Alert ({dpa_page})"
        out["official_url"] = official_source
        out["verification_status"] = "partially verified"
    elif dpa_page:
        out["secondary_source"] = "Digital Policy Alert"

    description = pick_description(events, publication_date=pub_date)
    if description and _is_placeholder_summary(out.get("summary")):
        out["summary"] = description.strip()

    return out


def scrape_policies_staging(
    *,
    fetch_descriptions: bool = True,
    use_llm_dates: bool = True,
    limit: int | None = None,
) -> pd.DataFrame:
    """Scrape DPA intervention pages to fix dates, descriptions, and official URLs."""
    path = resolve_staging_csv_path("policies")
    df = ensure_columns(read_staging_table("policies"), "policies")
    cache = load_scrape_cache()

    if DPA_AUTH_TOKEN:
        logger.info("DPA_AUTH_TOKEN set — fetching full descriptions via api.globaltradealert.org/dpa/event/")
    else:
        logger.info(
            "DPA_AUTH_TOKEN not set — event descriptions limited to ~250-char public preview; "
            "set DPA_AUTH_TOKEN in .env for full text"
        )

    indices = list(df.index)
    if limit is not None:
        indices = indices[:limit]

    stats = {"scraped": 0, "dates_fixed": 0, "official_found": 0, "desc_filled": 0, "llm_dates": 0}

    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as llm_client:
        total = len(indices)
        for n, idx in enumerate(indices, start=1):
            row = df.loc[idx]
            intervention_url = intervention_url_from_row(str(row.get("official_url") or ""))
            if not intervention_url.startswith("http"):
                continue

            events = scrape_intervention_timeline(
                intervention_url,
                fetch_descriptions=fetch_descriptions,
            )
            if not events:
                continue

            stats["scraped"] += 1
            old_pub = str(row.get("publication_date") or "")
            old_eff = str(row.get("effective_date") or "")
            old_summary = str(row.get("summary") or "")

            updated = _apply_scrape_to_row(
                row,
                events,
                use_llm_dates=use_llm_dates,
                llm_client=llm_client if use_llm_dates else None,
            )

            if (
                str(updated.get("publication_date") or "") != old_pub
                or str(updated.get("effective_date") or "") != old_eff
            ):
                stats["dates_fixed"] += 1
            if updated.get("official_url") != row.get("official_url") and pick_official_source_url(events):
                stats["official_found"] += 1
            if str(updated.get("summary") or "") != old_summary:
                stats["desc_filled"] += 1
            if use_llm_dates and needs_llm_date_review(
                str(updated.get("publication_date") or ""),
                str(updated.get("effective_date") or ""),
                events,
            ):
                stats["llm_dates"] += 1

            df.loc[idx] = updated
            cache[intervention_url] = {
                "timeline": events,
                "timeline_text": format_timeline_for_llm(events),
                "publication_date": str(updated.get("publication_date") or ""),
                "effective_date": str(updated.get("effective_date") or ""),
                "policy_status": str(updated.get("policy_status") or ""),
            }

            if n % 10 == 0 or n == total:
                logger.info("Scraped %d/%d interventions …", n, total)

    write_table(df, path.with_suffix(".xlsx"))
    save_scrape_cache(cache)
    logger.info(
        "Scrape policies: scraped=%d dates_fixed=%d official_sources=%d descriptions=%d cache=%s",
        stats["scraped"],
        stats["dates_fixed"],
        stats["official_found"],
        stats["desc_filled"],
        scrape_cache_path(),
    )
    return df
