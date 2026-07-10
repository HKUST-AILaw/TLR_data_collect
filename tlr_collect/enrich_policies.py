from __future__ import annotations

import logging
import re
from typing import Any, Literal

import httpx
import pandas as pd

from tlr_collect.io_utils import ensure_columns, read_staging_table, resolve_staging_csv_path, staging_path, write_table
from tlr_collect.scrape_policies import load_scrape_cache
from tlr_collect.scrape_dpa import intervention_url_from_row
from tlr_collect.llm.extract import LLM_TIMEOUT_SECONDS, extract_fields_sync

logger = logging.getLogger(__name__)

RuleDecision = Literal["include", "exclude", "review"]

BINDING_VALUES = frozenset({"yes", "no", "partial"})

# Strong Legal AI / legal-profession signals — auto-include without LLM screening.
_STRONG_INCLUDE_PATTERNS = (
    r"legal\s+ai\b",
    r"legal\s+tech\b",
    r"ai\s+(?:for\s+)?(?:lawyers?|attorneys?|judges?|courts?|judiciary|legal\s+profession)",
    r"(?:lawyers?|attorneys?|judges?|courts?|judiciary|bar\s+association|legal\s+services).{0,40}\bai\b",
    r"\bai\b.{0,40}(?:lawyers?|attorneys?|judges?|courts?|judiciary|bar\s+association|legal\s+services)",
    r"practice\s+of\s+law",
    r"automated\s+legal",
    r"ai\s+governance\s+framework",
    r"generative\s+ai.{0,30}(?:legal|lawyer|court|judicial)",
    r"(?:legal|lawyer|court|judicial).{0,30}generative\s+ai",
    r"ai\s+(?:in|for)\s+(?:the\s+)?(?:court|judiciary|legal)",
)

# Legal-system anchors used with a separate AI signal for moderate auto-include.
_LEGAL_SYSTEM_PATTERNS = (
    r"\bcourts?\b",
    r"\bjudiciary\b",
    r"\bjudicial\b",
    r"\blawyers?\b",
    r"\battorneys?\b",
    r"bar\s+association",
    r"legal\s+services",
    r"legal\s+profession",
    r"solicitors?\b",
    r"law\s+firms?\b",
    r"notary",
    r"prosecutor",
    r"litigation",
)

_AI_PATTERNS = (
    r"\bai\b",
    r"artificial\s+intelligence",
    r"generative\s+ai",
    r"large\s+language\s+model",
    r"\bllm\b",
    r"machine\s+learning",
    r"algorithmic",
)

# Clear non-Legal-AI topics — auto-exclude unless rescued by strong Legal AI signal.
_AUTO_EXCLUDE_PATTERNS = (
    r"whatsapp",
    r"privacy\s+policy\s+update",
    r"unilateral\s+conduct",
    r"messaging\s+service\s+provider",
    r"digital\s+payment",
    r"open\s+banking",
    r"cryptocurrenc",
    r"age\s+verification\s+requirement",
    r"deepfake\s+pornograph",
    r"online\s+safety\s+act",
    r"digital\s+service\s+tax",
    r"customs\s+duty",
)

_EXCLUDE_INSTRUMENT_TYPES = frozenset(
    {
        "Unilateral conduct regulation",
        "Copyright protection regulation",
        "Fair marketing and advertising practice requirement",
        "Age verification requirement",
        "Operational license requirement",
        "Quality of Service requirement",
    }
)

_INCLUDE_INSTRUMENT_TYPES = frozenset(
    {
        "Artificial Intelligence authority governance",
        "Artificial Intelligence regulation",
        "Professional standard",
        "Code of conduct",
        "Judicial guidance",
    }
)

LLM_ENRICH_FIELDS = frozenset(
    {
        "binding",
        "legal_ai_scope",
        "tlr_focus",
        "summary",
        "main_requirements",
        "issuing_body",
    }
)


def _is_empty(value: Any) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    return str(value).strip() == ""


def _row_text(row: pd.Series) -> str:
    parts = [
        row.get("title", ""),
        row.get("original_title", ""),
        row.get("instrument_type", ""),
        row.get("policy_status", ""),
        row.get("regulated_actor", ""),
        row.get("summary", ""),
        row.get("country_or_region", ""),
        row.get("issuing_body", ""),
    ]
    return " ".join(str(part) for part in parts if not _is_empty(part))


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _has_strong_legal_ai_signal(text: str) -> bool:
    return _matches_any(text, _STRONG_INCLUDE_PATTERNS)


def _has_legal_system_signal(text: str) -> bool:
    return _matches_any(text, _LEGAL_SYSTEM_PATTERNS)


def _has_ai_signal(text: str) -> bool:
    return _matches_any(text, _AI_PATTERNS)


def _is_placeholder_summary(value: Any) -> bool:
    text = str(value or "").strip()
    return bool(text) and len(text) <= 120 and " — " in text


def _is_placeholder_issuing_body(row: pd.Series) -> bool:
    body = str(row.get("issuing_body", "")).strip()
    country = str(row.get("country_or_region", "")).strip()
    return bool(body) and body == country


def rule_classify(row: pd.Series) -> RuleDecision:
    """Tier-1 rules: include / exclude / send to LLM review."""
    text = _row_text(row)
    low = text.lower()
    instrument = str(row.get("instrument_type", "")).strip()

    if _has_strong_legal_ai_signal(low):
        return "include"

    if instrument in _INCLUDE_INSTRUMENT_TYPES and _has_ai_signal(low):
        return "include"

    if _has_legal_system_signal(low) and _has_ai_signal(low):
        return "include"

    if _matches_any(low, _AUTO_EXCLUDE_PATTERNS) and not _has_strong_legal_ai_signal(low):
        return "exclude"

    if instrument in _EXCLUDE_INSTRUMENT_TYPES and not _has_legal_system_signal(low):
        return "exclude"

    if instrument in {"Content moderation regulation", "Content moderation authority governance"}:
        if not (_has_legal_system_signal(low) and _has_ai_signal(low)):
            return "exclude"

    return "review"


def _timeline_text_for_row(row: pd.Series, cache: dict[str, Any]) -> str:
    intervention_url = intervention_url_from_row(str(row.get("official_url") or ""))
    entry = cache.get(intervention_url) or {}
    return str(entry.get("timeline_text") or "").strip()


def _build_screen_payload(row: pd.Series, *, cache: dict[str, Any] | None = None) -> str:
    lines = [
        f"Title: {row.get('title', '')}",
        f"Intervention: {row.get('original_title', '')}",
        f"Jurisdiction: {row.get('country_or_region', '')}",
        f"Instrument type: {row.get('instrument_type', '')}",
        f"Status: {row.get('policy_status', '')}",
        f"Regulated actor: {row.get('regulated_actor', '')}",
        f"Summary stub: {row.get('summary', '')}",
    ]
    if cache:
        timeline = _timeline_text_for_row(row, cache)
        if timeline:
            lines.extend(["DPA timeline (date | action_type | status — description):", timeline])
    return "\n".join(lines)


def _build_enrich_payload(row: pd.Series, *, cache: dict[str, Any] | None = None) -> str:
    lines = [
        f"Title: {row.get('title', '')}",
        f"Intervention: {row.get('original_title', '')}",
        f"Jurisdiction: {row.get('country_or_region', '')}",
        f"Issuing body (draft): {row.get('issuing_body', '')}",
        f"Publication date: {row.get('publication_date', '')}",
        f"Effective date: {row.get('effective_date', '')}",
        f"Status: {row.get('policy_status', '')}",
        f"Instrument type: {row.get('instrument_type', '')}",
        f"Regulated actor: {row.get('regulated_actor', '')}",
        f"Current summary: {row.get('summary', '')}",
        f"Official URL: {row.get('official_url', '')}",
        f"Secondary source: {row.get('secondary_source', '')}",
    ]
    if cache:
        timeline = _timeline_text_for_row(row, cache)
        if timeline:
            lines.extend(["DPA timeline (date | action_type | status — description):", timeline])
    return "\n".join(lines)


def _normalize_binding(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in BINDING_VALUES:
        return text
    if text in {"y", "true", "binding"}:
        return "yes"
    if text in {"n", "false", "non-binding", "nonbinding"}:
        return "no"
    return ""


def _apply_enrichment(row: pd.Series, llm_fields: dict[str, Any], *, refresh_placeholders: bool) -> pd.Series:
    out = row.copy()
    for field in LLM_ENRICH_FIELDS:
        if field not in llm_fields:
            continue
        value = llm_fields[field]
        if _is_empty(value):
            continue

        current = out.get(field)
        should_write = _is_empty(current)

        if field == "binding":
            value = _normalize_binding(value)
            if not value:
                continue
            should_write = should_write or refresh_placeholders
        elif field in {"summary", "main_requirements"}:
            should_write = should_write or (refresh_placeholders and _is_placeholder_summary(current))
        elif field == "issuing_body":
            should_write = should_write or (refresh_placeholders and _is_placeholder_issuing_body(out))

        if should_write:
            out[field] = str(value).strip()

    return out


def _screen_with_llm(row: pd.Series, *, client: httpx.Client, cache: dict[str, Any] | None = None) -> tuple[bool, str]:
    title = str(row.get("title") or row.get("original_title") or "")
    try:
        result = extract_fields_sync(
            "policies",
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


def enrich_policies(
    *,
    use_llm: bool = True,
    use_llm_screen: bool = True,
    refresh_placeholders: bool = True,
    limit: int | None = None,
) -> pd.DataFrame:
    """Rule-based screen, optional LLM screen, then LLM field enrichment."""
    path = resolve_staging_csv_path("policies")
    df = ensure_columns(read_staging_table("policies"), "policies")

    indices = list(df.index)
    if limit is not None:
        indices = indices[:limit]

    excluded_rows: list[dict[str, Any]] = []
    drop_indices: list[Any] = []
    stats = {"rule_include": 0, "rule_exclude": 0, "rule_review": 0, "llm_exclude": 0, "llm_include": 0}
    scrape_cache = load_scrape_cache()

    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as llm_client:
        total = len(indices)
        for n, idx in enumerate(indices, start=1):
            row = df.loc[idx]
            title = str(row.get("title") or row.get("original_title") or "")
            decision = rule_classify(row)
            stats[f"rule_{decision}"] += 1

            if n % 10 == 0 or n == total:
                logger.info("Processing %d/%d …", n, total)

            if decision == "exclude":
                drop_indices.append(idx)
                excluded_rows.append(
                    {**row.to_dict(), "_exclude_stage": "rule", "_exclude_reason": "rule_auto_exclude"}
                )
                logger.debug("Rule exclude: %s", title[:90])
                continue

            if decision == "review" and use_llm and use_llm_screen:
                keep, reason = _screen_with_llm(row, client=llm_client, cache=scrape_cache)
                if not keep:
                    stats["llm_exclude"] += 1
                    drop_indices.append(idx)
                    excluded_rows.append(
                        {**row.to_dict(), "_exclude_stage": "llm_screen", "_exclude_reason": reason}
                    )
                    logger.debug("LLM exclude: %s — %s", title[:70], reason)
                    continue
                stats["llm_include"] += 1

            if not use_llm:
                continue

            try:
                llm_fields = extract_fields_sync(
                    "policies",
                    _build_enrich_payload(df.loc[idx], cache=scrape_cache),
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
                    refresh_placeholders=refresh_placeholders,
                )

    if drop_indices:
        df = df.drop(index=drop_indices)

    write_table(df, path.with_suffix(".xlsx"))

    if excluded_rows:
        excluded_path = path.with_name("04_policies_excluded.csv")
        excluded_df = pd.DataFrame(excluded_rows)
        write_table(excluded_df, excluded_path, also_csv=True)
        logger.info("Wrote %d excluded rows to %s", len(excluded_rows), excluded_path)

    logger.info(
        "Policies enrich: kept=%d excluded=%d | rule include=%d exclude=%d review=%d | llm exclude=%d",
        len(df),
        len(excluded_rows),
        stats["rule_include"],
        stats["rule_exclude"],
        stats["rule_review"],
        stats["llm_exclude"],
    )
    return df
