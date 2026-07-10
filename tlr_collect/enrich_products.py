from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

import httpx
import pandas as pd

from tlr_collect.config import DATE_END, DATE_START, HTTP_TIMEOUT_SECONDS, PRODUCT_LLM_ENRICH_TEXT_LIMIT, PRODUCT_LLM_SCREEN_TEXT_LIMIT
from tlr_collect.countries import normalize_country
from tlr_collect.discover_products import load_scrape_cache, scrape_cache_path
from tlr_collect.io_utils import ensure_columns, read_staging_table, resolve_staging_csv_path, write_table
from tlr_collect.llm.extract import LLM_TIMEOUT_SECONDS, extract_fields_sync
from tlr_collect.product_fetch import fetch_product_page, normalize_product_url

logger = logging.getLogger(__name__)

RuleDecision = Literal["include", "exclude", "review"]

_STRONG_INCLUDE_PATTERNS = (
    r"legal\s+ai\b",
    r"legal\s+tech\b",
    r"legaltech\b",
    r"law\s+next\b",
    r"legal\s+copilot\b",
    r"contract\s+review",
    r"legal\s+research",
    r"litigation\s+support",
    r"judicial\s+ai\b",
    r"court\s+ai\b",
    r"ai\s+(?:for\s+)?(?:lawyers?|attorneys?|legal)",
)

_STRONG_EXCLUDE_PATTERNS = (
    r"privacy\s+policy\s+update",
    r"cookie\s+policy",
    r"terms\s+of\s+service",
    r"job\s+opening",
    r"we\s+are\s+hiring",
    r"webinar\s+registration",
    r"subscribe\s+to\s+newsletter",
)

_LAUNCH_DATE_PATTERN = re.compile(r"\b(2026-[01-6][0-9]-[0-3][0-9])\b")

LLM_ENRICH_FIELDS = frozenset(
    {
        "product_name",
        "company",
        "launch_date",
        "release_type",
        "headquarters_country",
        "headquarters_city",
        "deployment_country",
        "target_jurisdiction",
        "product_type",
        "legal_tasks",
        "technical_method",
        "underlying_model",
        "official_url",
        "source_url",
        "summary",
    }
)

RELEASE_TYPES = frozenset(
    {
        "New launch",
        "GA",
        "Major update",
        "First deployment",
        "Other",
    }
)


def _is_empty(value: Any) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    return str(value).strip() == ""


def _row_text(row: pd.Series, cache: dict[str, Any]) -> str:
    parts = [
        str(row.get("product_name") or ""),
        str(row.get("company") or ""),
        str(row.get("summary") or ""),
    ]
    for url in (row.get("official_url"), row.get("source_url")):
        normalized = normalize_product_url(str(url or ""))
        entry = cache.get(normalized, {})
        if entry.get("title"):
            parts.append(str(entry["title"]))
        if entry.get("text"):
            parts.append(str(entry["text"]))
    return "\n".join(part for part in parts if part)


def _date_in_window(date_str: str) -> bool:
    value = str(date_str or "").strip()[:10]
    if len(value) != 10:
        return False
    return DATE_START <= value <= DATE_END


def rule_classify(row: pd.Series, *, cache: dict[str, Any]) -> RuleDecision:
    text = _row_text(row, cache).lower()
    if not text.strip():
        return "review"

    if any(re.search(pattern, text) for pattern in _STRONG_EXCLUDE_PATTERNS):
        if not any(re.search(pattern, text) for pattern in _STRONG_INCLUDE_PATTERNS):
            return "exclude"

    if any(re.search(pattern, text) for pattern in _STRONG_INCLUDE_PATTERNS):
        if _LAUNCH_DATE_PATTERN.search(text) or str(row.get("launch_date") or "").startswith("2026"):
            return "include"
        return "review"

    if "legal" in text and re.search(r"\b(ai|copilot|llm|generative)\b", text):
        return "review"

    return "exclude"


def _build_screen_payload(row: pd.Series, *, cache: dict[str, Any]) -> str:
    lines = [
        f"Product name (draft): {row.get('product_name', '')}",
        f"Company (draft): {row.get('company', '')}",
        f"Launch date (draft): {row.get('launch_date', '')}",
        f"Official URL: {row.get('official_url', '')}",
        f"Source URL: {row.get('source_url', '')}",
        "",
        "Page content:",
        _row_text(row, cache)[:PRODUCT_LLM_SCREEN_TEXT_LIMIT],
        "",
        "TLR inclusion window: 2026-01-01 to 2026-06-30.",
        "Include only if this is a Legal AI product with a confirmed or strongly evidenced "
        "launch/GA/major update/first deployment in that window.",
    ]
    return "\n".join(lines)


def _build_enrich_payload(row: pd.Series, *, cache: dict[str, Any]) -> str:
    lines = [
        f"Product name (draft): {row.get('product_name', '')}",
        f"Company (draft): {row.get('company', '')}",
        f"Launch date (draft): {row.get('launch_date', '')}",
        f"Release type (draft): {row.get('release_type', '')}",
        f"Official URL: {row.get('official_url', '')}",
        f"Source URL: {row.get('source_url', '')}",
        f"Current summary: {row.get('summary', '')}",
        "",
        "Source page content:",
        _row_text(row, cache)[:PRODUCT_LLM_ENRICH_TEXT_LIMIT],
    ]
    return "\n".join(lines)


def _normalize_release_type(value: Any) -> str:
    text = str(value or "").strip()
    if text in RELEASE_TYPES:
        return text
    lowered = text.lower()
    if "ga" in lowered or "general availability" in lowered:
        return "GA"
    if "major" in lowered and "update" in lowered:
        return "Major update"
    if "deploy" in lowered:
        return "First deployment"
    if "launch" in lowered or "release" in lowered:
        return "New launch"
    return "Other" if text else ""


def _apply_enrichment(row: pd.Series, llm_fields: dict[str, Any], *, refresh_empty: bool) -> pd.Series:
    out = row.copy()
    for field in LLM_ENRICH_FIELDS:
        if field not in llm_fields:
            continue
        value = llm_fields[field]
        if _is_empty(value):
            continue

        current = out.get(field)
        should_write = _is_empty(current) or refresh_empty

        if field == "release_type":
            value = _normalize_release_type(value)
            if not value:
                continue
        elif field == "headquarters_country":
            value = normalize_country(str(value)) or str(value).strip()
        elif field in {"official_url", "source_url"}:
            value = normalize_product_url(str(value))
            if not value:
                continue
            if field == "official_url" and not _is_empty(current):
                should_write = False
        elif field == "launch_date":
            value = str(value).strip()[:10]

        if should_write:
            out[field] = str(value).strip()

    launch = str(out.get("launch_date") or "").strip()
    official = str(out.get("official_url") or "").strip()
    source = str(out.get("source_url") or "").strip()
    if launch and _date_in_window(launch) and (official or source):
        if _is_empty(out.get("verification_status")):
            out["verification_status"] = "partially verified"
    elif _is_empty(out.get("verification_status")):
        out["verification_status"] = "needs verification"

    return out


def _screen_with_llm(row: pd.Series, *, client: httpx.Client, cache: dict[str, Any]) -> tuple[bool, str]:
    title = str(row.get("product_name") or row.get("company") or row.get("source_url") or "")
    try:
        result = extract_fields_sync(
            "products",
            _build_screen_payload(row, cache=cache),
            title=title,
            task="screen",
            client=client,
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("LLM screen failed for %s: %s", title[:80], exc)
        return True, "llm_screen_error_keep_for_review"

    decision = str(result.get("include_in_tlr", "")).strip().lower()
    reason = str(result.get("reason", "")).strip()
    if decision in {"yes", "y", "true", "include"}:
        return True, reason or "llm_include"
    if decision in {"no", "n", "false", "exclude"}:
        return False, reason or "llm_exclude"
    return True, reason or "llm_unclear_keep_for_review"


def _ensure_cache_for_row(
    row: pd.Series,
    cache: dict[str, Any],
    *,
    client: httpx.Client,
) -> None:
    for url in (row.get("source_url"), row.get("official_url")):
        normalized = normalize_product_url(str(url or ""))
        if not normalized or normalized in cache:
            continue
        cache[normalized] = fetch_product_page(normalized, client=client)


def enrich_products(
    *,
    use_llm: bool = True,
    use_llm_screen: bool = True,
    refresh_empty: bool = True,
    require_launch_date: bool = True,
    limit: int | None = None,
    refetch_missing: bool = False,
) -> pd.DataFrame:
    """Rule screen, optional LLM screen, LLM field enrichment for product staging."""
    path = resolve_staging_csv_path("products")
    df = ensure_columns(read_staging_table("products"), "products")
    cache = load_scrape_cache()

    indices = list(df.index)
    if limit is not None:
        indices = indices[:limit]

    excluded_rows: list[dict[str, Any]] = []
    drop_indices: list[Any] = []
    stats = {"rule_include": 0, "rule_exclude": 0, "rule_review": 0, "llm_exclude": 0, "fetched": 0}

    with httpx.Client(timeout=max(HTTP_TIMEOUT_SECONDS, LLM_TIMEOUT_SECONDS)) as http_client:
        if refetch_missing:
            for idx in indices:
                before = len(cache)
                _ensure_cache_for_row(df.loc[idx], cache, client=http_client)
                if len(cache) > before:
                    stats["fetched"] += 1

        with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as llm_client:
            total = len(indices)
            for n, idx in enumerate(indices, start=1):
                row = df.loc[idx]
                if refetch_missing:
                    _ensure_cache_for_row(row, cache, client=http_client)

                title = str(row.get("product_name") or row.get("company") or row.get("source_url") or "")
                decision = rule_classify(row, cache=cache)
                stats[f"rule_{decision}"] += 1

                if n % 10 == 0 or n == total:
                    logger.info("Processing %d/%d …", n, total)

                if decision == "exclude":
                    drop_indices.append(idx)
                    excluded_rows.append(
                        {**row.to_dict(), "_exclude_stage": "rule", "_exclude_reason": "rule_auto_exclude"}
                    )
                    continue

                if decision == "review" and use_llm and use_llm_screen:
                    keep, reason = _screen_with_llm(row, client=llm_client, cache=cache)
                    if not keep:
                        stats["llm_exclude"] += 1
                        drop_indices.append(idx)
                        excluded_rows.append(
                            {**row.to_dict(), "_exclude_stage": "llm_screen", "_exclude_reason": reason}
                        )
                        continue

                if not use_llm:
                    continue

                try:
                    llm_fields = extract_fields_sync(
                        "products",
                        _build_enrich_payload(df.loc[idx], cache=cache),
                        title=title,
                        task="enrich",
                        client=llm_client,
                    )
                except Exception as exc:  # pragma: no cover
                    logger.warning("LLM enrich failed for %s: %s", title[:80], exc)
                    continue

                if llm_fields:
                    df.loc[idx] = _apply_enrichment(
                        df.loc[idx],
                        llm_fields,
                        refresh_empty=refresh_empty,
                    )

                launch = str(df.loc[idx].get("launch_date") or "")
                if use_llm and require_launch_date and not _date_in_window(launch):
                    drop_indices.append(idx)
                    excluded_rows.append(
                        {
                            **df.loc[idx].to_dict(),
                            "_exclude_stage": "rule_date",
                            "_exclude_reason": "no_confirmed_2026H1_launch_date",
                        }
                    )

    if drop_indices:
        df = df.drop(index=drop_indices)

    write_table(df, path.with_suffix(".xlsx"))
    if cache:
        scrape_cache_path().write_text(
            json.dumps(cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if excluded_rows:
        excluded_path = path.with_name("02_products_excluded.csv")
        write_table(pd.DataFrame(excluded_rows), excluded_path, also_csv=True)
        logger.info("Wrote %d excluded rows to %s", len(excluded_rows), excluded_path)

    logger.info(
        "Products enrich: kept=%d excluded=%d | rule include=%d exclude=%d review=%d | llm exclude=%d | fetched=%d",
        len(df),
        len(excluded_rows),
        stats["rule_include"],
        stats["rule_exclude"],
        stats["rule_review"],
        stats["llm_exclude"],
        stats["fetched"],
    )
    return df
