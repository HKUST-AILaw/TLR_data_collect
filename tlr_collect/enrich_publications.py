from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import requests

from tlr_collect.collectors.publications import _openalex_headers
from tlr_collect.config import HTTP_TIMEOUT_SECONDS, OPENALEX_BASE, STAGING_DIR
from tlr_collect.countries import normalize_country
from tlr_collect.io_utils import ensure_columns, read_staging_table, resolve_staging_csv_path, write_table
from tlr_collect.llm.extract import LLM_TIMEOUT_SECONDS, extract_fields_sync

logger = logging.getLogger(__name__)

DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.I)
CODE_URL_RE = re.compile(r"https?://(?:www\.)?(?:github|gitlab)\.com/[\w\-./]+", re.I)
DATA_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:huggingface\.co/datasets|zenodo\.org/record|figshare\.com|dataverse)[\w\-./?=&%]+",
    re.I,
)
CODE_YES_RE = re.compile(
    r"\b(?:source\s+code|codebase|implementation)\s+(?:is|are)\s+(?:publicly\s+)?(?:available|released|open[- ]source)\b",
    re.I,
)
CODE_NO_RE = re.compile(r"\b(?:no|without)\s+(?:public\s+)?(?:source\s+)?code\b|\bcode\s+(?:is\s+)?not\s+(?:publicly\s+)?available\b", re.I)
DATA_YES_RE = re.compile(
    r"\b(?:dataset|data)\s+(?:is|are)\s+(?:publicly\s+)?(?:available|released|shared)\b|\bdata\s+availability\b",
    re.I,
)
DATA_NO_RE = re.compile(
    r"\b(?:no|without)\s+(?:public\s+)?(?:dataset|data)\b|\b(?:dataset|data)\s+(?:is|are)\s+not\s+(?:publicly\s+)?available\b",
    re.I,
)

LLM_ENRICH_FIELDS = frozenset({"key_result"})
LLM_CLASSIFY_FIELDS = frozenset(
    {
        "key_result",
        "legal_task",
        "technical_method",
        "trustworthiness_focus",
        "models",
        "dataset",
        "jurisdiction",
        "languages",
        "evaluation_method",
        "contribution",
    }
)
CHECKPOINT_EVERY = 25
CACHE_SAVE_EVERY = 50


def _is_empty(value: Any) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return True
    return str(value).strip() == ""


def _needs_llm_fields(row: pd.Series, fields: frozenset[str], *, refresh_empty: bool) -> bool:
    if refresh_empty:
        return any(_is_empty(row.get(field)) for field in fields)
    return bool(fields)


def _extract_doi(doi_or_url: str) -> str:
    match = DOI_RE.search(str(doi_or_url or ""))
    return match.group(1).lower() if match else ""


def _expand_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    max_pos = max(max(positions) for positions in inverted_index.values())
    words = [""] * (max_pos + 1)
    for word, positions in inverted_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(w for w in words if w).strip()


def _cache_path() -> Path:
    return STAGING_DIR / "03_publications_openalex_cache.json"


def _load_cache() -> dict[str, Any]:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    _cache_path().write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_openalex_work(doi: str, *, cache: dict[str, Any] | None = None) -> dict[str, Any]:
    doi = doi.strip().lower()
    if not doi:
        return {}

    if cache is not None and doi in cache:
        return cache[doi]

    url = f"{OPENALEX_BASE}/works/https://doi.org/{doi}"
    try:
        resp = requests.get(url, headers=_openalex_headers(), timeout=HTTP_TIMEOUT_SECONDS)
        if resp.status_code == 404:
            result: dict[str, Any] = {}
        else:
            resp.raise_for_status()
            result = resp.json()
    except requests.RequestException as exc:
        logger.warning("OpenAlex lookup failed for %s: %s", doi, exc)
        result = {}

    if cache is not None:
        cache[doi] = result
    return result


def affiliation_from_work(work: dict[str, Any]) -> str:
    authorships = work.get("authorships") or []
    if not authorships:
        return ""
    insts = authorships[0].get("institutions") or []
    if not insts:
        return ""
    return normalize_country(insts[0].get("country_code") or "")


def language_from_work(work: dict[str, Any]) -> str:
    lang = str(work.get("language") or "").strip()
    return lang[:20] if lang else ""


def _context_from_row(row: pd.Series) -> str:
    parts = [
        str(row.get("title") or ""),
        str(row.get("contribution") or ""),
    ]
    return "\n\n".join(p for p in parts if p.strip())


def _row_context(row: pd.Series, work: dict[str, Any]) -> str:
    abstract = _expand_abstract(work.get("abstract_inverted_index"))
    if abstract:
        return f"{_context_from_row(row)}\n\n{abstract}".strip()
    return _context_from_row(row)


def _needs_openalex_lookup(
    row: pd.Series,
    *,
    refresh_empty: bool,
    need_llm: bool,
) -> bool:
    if refresh_empty and _is_empty(row.get("affiliation_country")):
        return True
    if refresh_empty and _is_empty(row.get("languages")):
        return True
    if need_llm and len(_context_from_row(row).strip()) < 120:
        return True
    return False


def _row_needs_work(
    row: pd.Series,
    *,
    use_llm: bool,
    classify: bool,
    refresh_empty: bool,
) -> bool:
    if refresh_empty and _is_empty(row.get("affiliation_country")):
        return True
    if refresh_empty and _is_empty(row.get("languages")):
        return True
    if refresh_empty and (_is_empty(row.get("code_available")) or _is_empty(row.get("data_available"))):
        return True
    enrich_targets = LLM_CLASSIFY_FIELDS if classify else LLM_ENRICH_FIELDS
    if use_llm and _needs_llm_fields(row, enrich_targets, refresh_empty=refresh_empty):
        if _context_from_row(row).strip() or _extract_doi(str(row.get("doi_or_url") or "")):
            return True
    return False


def detect_code_data_availability(text: str) -> tuple[str, str]:
    text = str(text or "")
    if not text.strip():
        return "", ""

    code = ""
    data = ""

    if CODE_URL_RE.search(text) or CODE_YES_RE.search(text):
        code = "yes"
    elif CODE_NO_RE.search(text):
        code = "no"

    if DATA_URL_RE.search(text) or DATA_YES_RE.search(text):
        data = "yes"
    elif DATA_NO_RE.search(text):
        data = "no"

    return code, data


def _apply_field(row: pd.Series, field: str, value: str, *, refresh_empty: bool) -> bool:
    value = str(value or "").strip()
    if not value:
        return False
    if refresh_empty and not _is_empty(row.get(field)):
        return False
    row[field] = value
    return True


def _apply_llm_fields(
    row: pd.Series,
    fields: dict[str, Any],
    allowed: frozenset[str],
    *,
    refresh_empty: bool,
) -> tuple[pd.Series, dict[str, int]]:
    out = row.copy()
    filled: dict[str, int] = {}
    for key in allowed:
        if key not in fields:
            continue
        if _apply_field(out, key, str(fields.get(key) or ""), refresh_empty=refresh_empty):
            filled[key] = 1
    return out, filled


def enrich_publications(
    *,
    use_llm: bool = True,
    classify: bool = False,
    refresh_empty: bool = True,
    limit: int | None = None,
    only_missing_key_result: bool = False,
) -> pd.DataFrame:
    """Fill affiliation_country (OpenAlex), code/data (rules), key_result + taxonomy (LLM)."""
    path = resolve_staging_csv_path("publications")
    df = ensure_columns(read_staging_table("publications"), "publications")
    cache = _load_cache()

    if only_missing_key_result and classify:
        logger.warning("--only-missing-key-result ignores --classify and fills key_result only")
        classify = False

    indices = list(df.index)
    if only_missing_key_result:
        indices = [idx for idx in indices if _is_empty(df.at[idx, "key_result"])]
    if limit is not None:
        indices = indices[:limit]

    stats: dict[str, int] = {
        "openalex_hits": 0,
        "affiliation_filled": 0,
        "language_filled": 0,
        "key_result_filled": 0,
        "code_filled": 0,
        "data_filled": 0,
        "llm_calls": 0,
    }
    for field in LLM_CLASSIFY_FIELDS:
        if field != "key_result":
            stats[f"{field}_filled"] = 0

    out_path = path.with_suffix(".xlsx")
    cache_dirty = False
    skipped = 0

    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as llm_client:
        total = len(indices)
        for n, idx in enumerate(indices, start=1):
            row = df.loc[idx]
            enrich_targets = LLM_CLASSIFY_FIELDS if classify else LLM_ENRICH_FIELDS
            need_llm = use_llm and _needs_llm_fields(row, enrich_targets, refresh_empty=refresh_empty)

            if only_missing_key_result:
                if not use_llm or not _is_empty(row.get("key_result")):
                    skipped += 1
                    continue
                need_llm = True
            else:
                if not _row_needs_work(
                    row,
                    use_llm=use_llm,
                    classify=classify,
                    refresh_empty=refresh_empty,
                ):
                    skipped += 1
                    continue

            doi = _extract_doi(str(row.get("doi_or_url") or ""))
            work: dict[str, Any] = {}
            if not only_missing_key_result and doi and _needs_openalex_lookup(row, refresh_empty=refresh_empty, need_llm=need_llm):
                before = len(cache)
                work = fetch_openalex_work(doi, cache=cache)
                if len(cache) > before:
                    cache_dirty = True
            if work:
                stats["openalex_hits"] += 1

            if refresh_empty and _is_empty(row.get("affiliation_country")):
                country = affiliation_from_work(work)
                if country:
                    df.at[idx, "affiliation_country"] = country
                    stats["affiliation_filled"] += 1

            if refresh_empty and _is_empty(row.get("languages")):
                lang = language_from_work(work)
                if lang:
                    df.at[idx, "languages"] = lang
                    stats["language_filled"] += 1

            context = _row_context(row, work)

            if not only_missing_key_result and refresh_empty and (_is_empty(row.get("code_available")) or _is_empty(row.get("data_available"))):
                code, data = detect_code_data_availability(context)
                if code and _is_empty(row.get("code_available")):
                    df.at[idx, "code_available"] = code
                    stats["code_filled"] += 1
                if data and _is_empty(row.get("data_available")):
                    df.at[idx, "data_available"] = data
                    stats["data_filled"] += 1

            if need_llm and context.strip():
                if n % 10 == 0 or n == total:
                    logger.info("Enriching %d/%d …", n, total)
                task = "classify" if classify else "enrich"
                try:
                    llm_fields = extract_fields_sync(
                        "publications",
                        context[:8000],
                        title=str(row.get("title") or ""),
                        task=task,
                        client=llm_client,
                    )
                    stats["llm_calls"] += 1
                except Exception as exc:  # pragma: no cover
                    logger.warning("LLM enrich failed for %s: %s", str(row.get("title", ""))[:80], exc)
                    llm_fields = {}

                if llm_fields:
                    allowed = LLM_CLASSIFY_FIELDS if classify else LLM_ENRICH_FIELDS
                    updated, filled = _apply_llm_fields(
                        df.loc[idx],
                        llm_fields,
                        allowed,
                        refresh_empty=refresh_empty,
                    )
                    df.loc[idx] = updated
                    if filled.get("key_result"):
                        stats["key_result_filled"] += 1
                    for field, count in filled.items():
                        key = f"{field}_filled"
                        if field != "key_result" and key in stats:
                            stats[key] += count

            if doi and cache_dirty and n % 5 == 0:
                time.sleep(0.15)

            if n % CHECKPOINT_EVERY == 0:
                write_table(ensure_columns(df, "publications"), out_path)
                if cache_dirty and n % CACHE_SAVE_EVERY == 0:
                    _save_cache(cache)
                    cache_dirty = False
                logger.info("Checkpoint saved at row %d/%d → %s", n, total, out_path)

    df = ensure_columns(df, "publications")
    write_table(df, out_path)
    _save_cache(cache)

    classify_bits = [
        f"{field}={stats.get(f'{field}_filled', 0)}"
        for field in sorted(LLM_CLASSIFY_FIELDS - {"key_result"})
    ] if classify else []

    logger.info(
        "Publications enrich: rows=%d skipped=%d | OpenAlex hits=%d | affiliation=%d | language=%d | "
        "key_result=%d | code=%d | data=%d | llm_calls=%d%s",
        len(df),
        skipped,
        stats["openalex_hits"],
        stats["affiliation_filled"],
        stats["language_filled"],
        stats["key_result_filled"],
        stats["code_filled"],
        stats["data_filled"],
        stats["llm_calls"],
        (" | " + " | ".join(classify_bits)) if classify_bits else "",
    )
    return df
