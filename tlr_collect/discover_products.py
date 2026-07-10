from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from tlr_collect.config import (
    DISCOVERY_MAX_LINKS_PER_SEED,
    HTTP_TIMEOUT_SECONDS,
    PRODUCT_DISCOVERY_SEEDS,
    PRODUCT_SERP_QUERIES,
    SERPAPI_API_KEY,
    SERPAPI_RESULTS_PER_QUERY,
)
from tlr_collect.io_utils import assign_ids, ensure_columns, read_staging_table, resolve_staging_csv_path, staging_path, write_table
from tlr_collect.product_fetch import (
    discover_links_from_page,
    fetch_product_page,
    looks_like_product_detail_url,
    normalize_product_url,
    should_skip_url,
)

logger = logging.getLogger(__name__)

DISCOVERED_URLS_NAME = "02_products_discovered_urls.json"
SCRAPE_CACHE_NAME = "02_products_scrape_cache.json"


def discovered_urls_path() -> Path:
    return staging_path("products").with_name(DISCOVERED_URLS_NAME)


def scrape_cache_path() -> Path:
    return staging_path("products").with_name(SCRAPE_CACHE_NAME)


def load_scrape_cache() -> dict[str, Any]:
    path = scrape_cache_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read product scrape cache %s: %s", path, exc)
        return {}


def save_scrape_cache(cache: dict[str, Any]) -> None:
    scrape_cache_path().write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def load_discovered_urls() -> dict[str, Any]:
    path = discovered_urls_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read discovered URLs %s: %s", path, exc)
        return {}


def save_discovered_urls(data: dict[str, Any]) -> None:
    discovered_urls_path().write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_urls_from_serpapi(
    queries: list[str] | None = None,
    *,
    client: httpx.Client,
) -> list[tuple[str, str]]:
    if not SERPAPI_API_KEY:
        logger.info("SERPAPI_API_KEY not set — skipping SerpAPI discovery")
        return []

    selected = queries or PRODUCT_SERP_QUERIES
    results: list[tuple[str, str]] = []
    seen: set[str] = set()

    for query in selected:
        params = {
            "api_key": SERPAPI_API_KEY,
            "engine": "google",
            "q": query,
            "num": SERPAPI_RESULTS_PER_QUERY,
            "hl": "en",
        }
        try:
            response = client.get("https://serpapi.com/search.json", params=params)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            logger.warning("SerpAPI query failed (%s): %s", query[:60], exc)
            continue

        for item in data.get("organic_results", []):
            url = normalize_product_url(str(item.get("link") or ""))
            if not url or url in seen or should_skip_url(url):
                continue
            seen.add(url)
            results.append((url, f"serpapi:{query[:80]}"))

    return results


def discover_urls_from_seeds(
    seeds: list[str] | None = None,
    *,
    client: httpx.Client,
    max_links_per_seed: int | None = None,
) -> list[tuple[str, str]]:
    limit = max_links_per_seed or DISCOVERY_MAX_LINKS_PER_SEED
    selected = seeds or PRODUCT_DISCOVERY_SEEDS
    results: list[tuple[str, str]] = []
    seen: set[str] = set()

    for seed in selected:
        seed = seed.strip()
        if not seed:
            continue
        logger.info("Link discovery from seed: %s", seed)
        links = discover_links_from_page(seed, client=client, max_links=limit)
        for url in links:
            if url in seen:
                continue
            seen.add(url)
            results.append((url, f"seed:{seed}"))
        logger.info("  found %d links", len(links))

    return results


def _existing_row_urls(df: pd.DataFrame) -> set[str]:
    urls: set[str] = set()
    for col in ("official_url", "source_url"):
        if col not in df.columns:
            continue
        for value in df[col].astype(str):
            normalized = normalize_product_url(value)
            if normalized:
                urls.add(normalized)
    return urls


def _blank_product_row(url: str, *, discovery_source: str) -> dict[str, str]:
    official = url if looks_like_product_detail_url(url) else ""
    return {
        "product_id": "",
        "product_name": "",
        "company": "",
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
        "official_url": official,
        "source_url": url,
        "summary": "",
        "verification_status": "",
        "_discovery_source": discovery_source,
    }


def discover_products(
    *,
    use_serpapi: bool = True,
    use_seeds: bool = True,
    fetch_pages: bool = True,
    serp_queries: list[str] | None = None,
    seed_urls: list[str] | None = None,
    limit_urls: int | None = None,
) -> pd.DataFrame:
    """Discover product candidate URLs via SerpAPI + directory seeds, fetch pages, merge staging."""
    path = resolve_staging_csv_path("products")
    df = ensure_columns(read_staging_table("products"), "products")
    existing_urls = _existing_row_urls(df)

    discovered_meta = load_discovered_urls()
    scrape_cache = load_scrape_cache()

    candidates: list[tuple[str, str]] = []
    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        if use_seeds:
            candidates.extend(discover_urls_from_seeds(seed_urls, client=client))
        if use_serpapi:
            candidates.extend(discover_urls_from_serpapi(serp_queries, client=client))

        new_pairs: list[tuple[str, str]] = []
        for url, source in candidates:
            if url in existing_urls:
                continue
            if url in discovered_meta:
                continue
            new_pairs.append((url, source))

        if limit_urls is not None:
            new_pairs = new_pairs[:limit_urls]

        logger.info(
            "Discovery: total_candidates=%d new_urls=%d (existing=%d)",
            len(candidates),
            len(new_pairs),
            len(existing_urls),
        )

        new_rows: list[dict[str, str]] = []
        for index, (url, source) in enumerate(new_pairs, start=1):
            discovered_meta[url] = {"discovery_source": source, "fetched": False}
            row = _blank_product_row(url, discovery_source=source)
            new_rows.append({k: v for k, v in row.items() if not k.startswith("_")})

            if fetch_pages:
                fetched = fetch_product_page(url, client=client)
                scrape_cache[url] = {
                    **fetched,
                    "discovery_source": source,
                }
                discovered_meta[url]["fetched"] = "error" not in fetched
                if fetched.get("title") and not row.get("product_name"):
                    # Keep title in cache only; enrich will set product_name.
                    pass

            if index % 10 == 0 or index == len(new_pairs):
                logger.info("Fetched %d/%d new URLs …", index, len(new_pairs))

    if new_rows:
        extra = ensure_columns(pd.DataFrame(new_rows), "products")
        df = pd.concat([df, extra], ignore_index=True)
        df = assign_ids(df, "products")

    write_table(df, path.with_suffix(".xlsx"))
    save_scrape_cache(scrape_cache)
    save_discovered_urls(discovered_meta)
    logger.info(
        "Discover products: added=%d staging_rows=%d cache=%s",
        len(new_rows),
        len(df),
        scrape_cache_path(),
    )
    return df
