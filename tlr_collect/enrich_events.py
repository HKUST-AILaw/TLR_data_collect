from __future__ import annotations

import logging
from typing import Any

import httpx
import pandas as pd

from tlr_collect.collectors.events import build_aiid_context, get_aiid_snapshot_bundle
from tlr_collect.countries import normalize_country
from tlr_collect.fields import EVENT_TYPES
from tlr_collect.io_utils import ensure_columns, read_staging_table, staging_path, write_table
from tlr_collect.llm.extract import LLM_TIMEOUT_SECONDS, extract_fields_sync

logger = logging.getLogger(__name__)

# Populated deterministically from AIID — never overwrite in LLM pass.
AIID_LOCKED_FIELDS = frozenset(
    {
        "date",
        "title",
        "original_title",
        "summary",
        "official_source",
        "secondary_source",
        "source_date",
        "actor",
        "product_name",
    }
)

# Rule + LLM candidates (heuristic script values are refreshed by default).
LLM_TARGET_FIELDS = frozenset(
    {
        "country",
        "jurisdiction",
        "event_type",
        "actor_type",
        "tlr_issue",
        "importance",
        "verification_status",
    }
)


def _is_empty(value: Any) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    return str(value).strip() == ""


def _apply_aiid_rule_enrichment(row: pd.Series, ctx: dict[str, Any]) -> pd.Series:
    out = row.copy()
    if _is_empty(out.get("country")) and ctx.get("country_hint"):
        out["country"] = ctx["country_hint"]
    if _is_empty(out.get("jurisdiction")) and ctx.get("jurisdiction_hint"):
        out["jurisdiction"] = ctx["jurisdiction_hint"]
    if _is_empty(out.get("verification_status")) and len(ctx.get("reports", [])) >= 2:
        out["verification_status"] = "partially verified"
    return out


def _build_llm_payload(row: pd.Series, ctx: dict[str, Any]) -> str:
    incident = ctx.get("incident", {})
    parts = [
        f"Title: {row.get('title', '')}",
        f"Date: {row.get('date', '')}",
        f"AIID incident_id: {ctx.get('incident_id', '')}",
        f"Description: {incident.get('description', '') or row.get('summary', '')}",
        f"Deployers: {incident.get('Alleged deployer of AI system', '')}",
        f"Harmed parties: {incident.get('Alleged harmed or nearly harmed parties', '')}",
        f"MIT taxonomy: {ctx.get('mit_hints', '')}",
        f"Harmed-party hints: {ctx.get('harmed_hints', '')}",
        f"Current draft fields: event_type={row.get('event_type')}, actor_type={row.get('actor_type')}, "
        f"tlr_issue={row.get('tlr_issue')}, importance={row.get('importance')}, "
        f"country={row.get('country')}, jurisdiction={row.get('jurisdiction')}",
        f"Official source: {row.get('official_source', '')}",
        f"Report excerpts:\n{ctx.get('report_text', '')[:8000]}",
    ]
    return "\n\n".join(parts)


def enrich_events(
    *,
    use_llm: bool = True,
    refresh_heuristics: bool = True,
    limit: int | None = None,
) -> pd.DataFrame:
    """Rule-fill from AIID snapshot, then optional LLM for missing/heuristic fields."""
    path = staging_path("events")
    df = ensure_columns(read_staging_table("events"), "events")
    bundle = get_aiid_snapshot_bundle()
    if bundle is None:
        logger.warning("AIID snapshot not found; skipping rule enrichment")

    indices = list(df.index)
    if limit is not None:
        indices = indices[:limit]

    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as llm_client:
        total = len(indices)
        for n, idx in enumerate(indices, start=1):
            title = str(df.at[idx, "original_title"] or df.at[idx, "title"] or "")
            if n % 10 == 0 or n == total:
                logger.info("Processing %d/%d …", n, total)
            ctx = build_aiid_context(title, bundle) if bundle and title else {}

            if ctx:
                df.loc[idx] = _apply_aiid_rule_enrichment(df.loc[idx], ctx)

            if not use_llm:
                continue

            payload = _build_llm_payload(df.loc[idx], ctx)
            try:
                llm_fields = extract_fields_sync("events", payload, title=title, client=llm_client)
            except Exception as exc:  # pragma: no cover
                err = str(exc).strip() or type(exc).__name__
                logger.warning("LLM enrichment failed for %s: %s", title[:80], err)
                continue

            if not llm_fields:
                continue

            for field in LLM_TARGET_FIELDS:
                if field not in llm_fields:
                    continue
                value = llm_fields[field]
                if _is_empty(value):
                    continue
                current = df.at[idx, field]
                if refresh_heuristics or _is_empty(current):
                    if field == "country":
                        value = normalize_country(str(value)) or str(value)
                    if field == "event_type" and value not in EVENT_TYPES:
                        continue
                    if field == "importance":
                        value = str(value).strip().lower().capitalize()
                    df.at[idx, field] = value

    write_table(df, path)
    logger.info("Enriched %d event rows (llm=%s)", len(df), use_llm)
    return df
