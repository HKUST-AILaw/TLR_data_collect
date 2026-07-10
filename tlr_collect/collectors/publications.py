from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any

import pandas as pd
import requests

from tlr_collect.config import (
    DATE_END,
    DATE_START,
    OPENALEX_BASE,
    OPENALEX_EMAIL,
    PUBLICATION_SEARCH_TERMS,
    RAW_DIR,
)
from tlr_collect.countries import normalize_country
from tlr_collect.io_utils import ensure_columns, staging_path, write_table, apply_row_limit

logger = logging.getLogger(__name__)

A_VENUES = {
    "icail", "acl", "aaai", "aies", "facct", "chi", "neurips", "icml", "iclr",
    "emnlp", "naacl", "coling", "jurix",
}


def _openalex_headers() -> dict[str, str]:
    h = {"Accept": "application/json"}
    if OPENALEX_EMAIL:
        h["User-Agent"] = f"mailto:{OPENALEX_EMAIL}"
    return h


def _in_date_range(d: str | None) -> bool:
    if not d:
        return False
    try:
        dt = datetime.strptime(d[:10], "%Y-%m-%d").date()
        start = datetime.strptime(DATE_START, "%Y-%m-%d").date()
        end = datetime.strptime(DATE_END, "%Y-%m-%d").date()
        return start <= dt <= end
    except ValueError:
        return False


def _venue_quality(venue: str, pub_type: str) -> str:
    v = (venue or "").lower()
    pt = (pub_type or "").lower()
    if any(x in v for x in A_VENUES) or pt in {"journal", "conference", "proceedings"}:
        return "A"
    if pt in {"preprint", "posted-content"} or "arxiv" in v or "ssrn" in v:
        return "B"
    if "workshop" in v or pt == "workshop":
        return "C"
    return "B"


def _parse_openalex_work(work: dict[str, Any]) -> dict[str, Any]:
    title = work.get("title") or work.get("display_name") or ""
    pub_date = (work.get("publication_date") or "")[:10]
    doi = work.get("doi") or ""
    if doi.startswith("https://doi.org/"):
        doi = doi.replace("https://doi.org/", "")

    authorships = work.get("authorships") or []
    authors = "; ".join(
        (a.get("author") or {}).get("display_name", "")
        for a in authorships[:10]
        if (a.get("author") or {}).get("display_name")
    )
    first_country = ""
    if authorships:
        insts = authorships[0].get("institutions") or []
        if insts:
            first_country = normalize_country(insts[0].get("country_code") or "")

    primary = work.get("primary_location") or {}
    source = primary.get("source") or {}
    venue = source.get("display_name") or ""
    platform = source.get("host_organization_name") or source.get("type") or ""
    pub_type = (work.get("type") or "").replace("_", " ")

    oa_url = primary.get("landing_page_url") or work.get("id") or ""
    abstract = (work.get("abstract_inverted_index") or {})
    # abstract inverted index not expanded here — contribution left for manual/LLM

    return {
        "title": title,
        "authors": authors,
        "publication_date": pub_date,
        "publication_status": pub_type or "preprint",
        "venue": venue,
        "platform": platform,
        "doi_or_url": doi or oa_url,
        "quality_level": _venue_quality(venue, pub_type),
        "affiliation_country": first_country,
        "legal_task": "",
        "technical_method": "",
        "models": "",
        "dataset": "",
        "jurisdiction": "",
        "languages": "",
        "evaluation_method": "",
        "trustworthiness_focus": "",
        "contribution": "",
        "key_result": "",
        "code_available": "yes" if work.get("open_access", {}).get("is_oa") else "",
        "data_available": "",
        "verification_status": "partially verified" if doi else "",
        "_openalex_id": work.get("id", ""),
        "_abstract_present": bool(abstract),
    }


def fetch_openalex(term: str, per_page: int = 50, max_pages: int = 5) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cursor = "*"
    pages = 0
    params_base = {
        "filter": f"from_publication_date:{DATE_START},to_publication_date:{DATE_END}",
        "search": term,
        "per-page": per_page,
        "cursor": cursor,
    }
    while pages < max_pages:
        params = {**params_base, "cursor": cursor}
        resp = requests.get(f"{OPENALEX_BASE}/works", params=params, headers=_openalex_headers(), timeout=60)
        resp.raise_for_status()
        data = resp.json()
        for w in data.get("results", []):
            results.append(_parse_openalex_work(w))
        cursor = (data.get("meta") or {}).get("next_cursor")
        pages += 1
        if not cursor:
            break
        time.sleep(0.2)
    return results


def fetch_arxiv(term: str, max_results: int = 100) -> list[dict[str, Any]]:
    try:
        import arxiv
    except ImportError:
        logger.warning("arxiv package not installed; skipping arXiv fetch")
        return []

    client = arxiv.Client()
    query = f'({term}) AND submittedDate:[202601010000 TO 202606302359]'
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.SubmittedDate)

    rows: list[dict[str, Any]] = []
    for paper in client.results(search):
        pub_date = paper.published.strftime("%Y-%m-%d") if paper.published else ""
        if not _in_date_range(pub_date):
            continue
        rows.append(
            {
                "title": paper.title.replace("\n", " ").strip(),
                "authors": "; ".join(a.name for a in paper.authors[:10]),
                "publication_date": pub_date,
                "publication_status": "preprint",
                "venue": "arXiv",
                "platform": "arXiv",
                "doi_or_url": paper.doi or paper.entry_id,
                "quality_level": "B",
                "affiliation_country": "",
                "legal_task": "",
                "technical_method": "",
                "models": "",
                "dataset": "",
                "jurisdiction": "",
                "languages": "",
                "evaluation_method": "",
                "trustworthiness_focus": "",
                "contribution": (paper.summary or "")[:200],
                "key_result": "",
                "code_available": "",
                "data_available": "",
                "verification_status": "partially verified",
                "_openalex_id": "",
            }
        )
    return rows


def collect_publications(
    max_pages: int = 3,
    include_arxiv: bool = True,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    all_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _at_limit() -> bool:
        return limit is not None and len(all_rows) >= limit

    for term in PUBLICATION_SEARCH_TERMS:
        if _at_limit():
            break
        logger.info("OpenAlex search: %s", term)
        try:
            batch = fetch_openalex(term, max_pages=max_pages)
        except requests.RequestException as exc:
            logger.error("OpenAlex failed for %r: %s", term, exc)
            continue
        for row in batch:
            if _at_limit():
                break
            key = row.get("doi_or_url") or row.get("_openalex_id") or row.get("title", "")
            if key in seen_ids:
                continue
            seen_ids.add(key)
            all_rows.append(row)

        if include_arxiv and not _at_limit():
            arxiv_cap = 30 if limit is None else max(0, limit - len(all_rows))
            for row in fetch_arxiv(term, max_results=arxiv_cap or 1):
                if _at_limit():
                    break
                key = row.get("doi_or_url") or row.get("title", "")
                if key in seen_ids:
                    continue
                seen_ids.add(key)
                all_rows.append(row)

    df = pd.DataFrame(all_rows)
    if "_openalex_id" in df.columns:
        df = df.drop(columns=["_openalex_id", "_abstract_present"], errors="ignore")

    df = ensure_columns(df, "publications")
    raw_file = RAW_DIR / "publications" / f"openalex_{DATE_START}_{DATE_END}.json"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(raw_file, orient="records", force_ascii=False, indent=2)

    out = staging_path("publications")
    write_table(df, out)
    logger.info("Wrote %d publication candidates to %s", len(df), out)
    return df
