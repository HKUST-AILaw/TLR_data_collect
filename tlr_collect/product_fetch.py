from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "TLR-research/1.0 (+legal-ai-product-discovery)"}

SKIP_URL_PARTS = (
    "/login",
    "/signin",
    "/signup",
    "/register",
    "/cart",
    "/privacy",
    "/terms",
    "/cookie",
    "/sitemap",
    "/contact",
    "/about-us",
    "/careers",
    "/wp-json",
    "/feed",
    ".xml",
)

PRODUCT_URL_HINTS = (
    "/product",
    "/products/",
    "/vendor",
    "/vendors/",
    "/company",
    "/companies/",
    "/directory/",
    "/legal-ai",
    "/legaltech",
    "/software",
    "/platform",
    "/tool/",
    "/tools/",
    "/release",
    "/blog/",
    "/news/",
    "/announce",
    "/launch",
    "/press",
    "/changelog",
    "/updates/",
)

LEGAL_RELEVANCE_PATTERN = re.compile(
    r"\b("
    r"legal|lawyer|attorney|litigation|contract|court|judicial|compliance|"
    r"paralegal|solicitor|law\s+firm|legaltech|legal\s+tech|legal\s+ai|"
    r"case\s+law|legal\s+research|legal\s+draft"
    r")\b",
    re.IGNORECASE,
)

AI_SIGNAL_PATTERN = re.compile(
    r"\b(ai|artificial intelligence|generative|llm|copilot|agent|machine learning)\b",
    re.IGNORECASE,
)


def normalize_product_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if not parsed.scheme.startswith("http"):
        return ""
    return parsed._replace(fragment="", query="").geturl().rstrip("/")


def should_skip_url(url: str) -> bool:
    lowered = url.lower()
    if not lowered.startswith("http"):
        return True
    if any(part in lowered for part in SKIP_URL_PARTS):
        return True
    if lowered.endswith((".jpg", ".jpeg", ".png", ".gif", ".zip", ".css", ".js")):
        return True
    return False


def looks_like_product_detail_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    if should_skip_url(url):
        return False
    if any(hint in path for hint in PRODUCT_URL_HINTS):
        return True
    segments = [segment for segment in path.split("/") if segment]
    return len(segments) >= 2


def link_is_product_relevant(url: str, link_text: str) -> bool:
    blob = f"{url} {link_text}"
    return bool(LEGAL_RELEVANCE_PATTERN.search(blob) and AI_SIGNAL_PATTERN.search(blob))


def same_site(candidate: str, base_netloc: str) -> bool:
    candidate_netloc = urlparse(candidate).netloc.lower()
    base = base_netloc.lower()
    if candidate_netloc == base:
        return True
    if candidate_netloc.endswith(base) or base.endswith(candidate_netloc):
        return True
    base_root = ".".join(base.split(".")[-2:])
    candidate_root = ".".join(candidate_netloc.split(".")[-2:])
    return base_root == candidate_root and base_root.count(".") >= 1


def discover_links_from_page(
    seed_url: str,
    *,
    client: httpx.Client,
    max_links: int = 40,
) -> list[str]:
    """Parse same-site links from a directory/index page."""
    try:
        response = client.get(seed_url, headers=HEADERS, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Link discovery failed for %s: %s", seed_url, exc)
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    base_netloc = urlparse(seed_url).netloc
    discovered: list[str] = []
    seen: set[str] = {normalize_product_url(seed_url)}

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        absolute = normalize_product_url(urljoin(seed_url, href))
        if not absolute or absolute in seen:
            continue
        if not same_site(absolute, base_netloc):
            continue
        if should_skip_url(absolute):
            continue
        if not looks_like_product_detail_url(absolute):
            continue
        link_text = anchor.get_text(" ", strip=True)
        if not link_is_product_relevant(absolute, link_text):
            continue
        seen.add(absolute)
        discovered.append(absolute)
        if len(discovered) >= max_links:
            break

    return discovered


def _extract_main_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    for selector in ("article", "main", '[role="main"]', ".entry-content", ".post-content"):
        node = soup.select_one(selector)
        if node:
            text = node.get_text("\n", strip=True)
            if len(text) >= 200:
                return text

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = "\n".join(p for p in paragraphs if len(p) >= 40)
    if text:
        return text

    return soup.get_text("\n", strip=True)


def fetch_product_page(url: str, *, client: httpx.Client) -> dict[str, Any]:
    """Fetch a URL and return title + text for LLM enrichment."""
    normalized = normalize_product_url(url)
    if not normalized or should_skip_url(normalized):
        return {"url": url, "error": "skipped_url", "title": "", "text": ""}

    if normalized.lower().endswith(".pdf"):
        return {
            "url": normalized,
            "title": normalized.rsplit("/", 1)[-1],
            "text": f"PDF document at {normalized}",
            "content_type": "pdf",
        }

    try:
        response = client.get(normalized, headers=HEADERS, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Fetch failed for %s: %s", normalized, exc)
        return {"url": normalized, "error": str(exc), "title": "", "text": ""}

    content_type = response.headers.get("content-type", "")
    if "html" not in content_type.lower() and "text/" not in content_type.lower():
        return {
            "url": normalized,
            "title": normalized,
            "text": f"Non-HTML resource ({content_type}) at {normalized}",
            "content_type": content_type,
        }

    soup = BeautifulSoup(response.text, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip() or title

    description = ""
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc and meta_desc.get("content"):
        description = meta_desc["content"].strip()

    body = _extract_main_text(soup)
    text_parts = [part for part in (title, description, body) if part]
    text = "\n\n".join(text_parts)
    if len(text) > 12000:
        text = text[:12000]

    return {
        "url": normalized,
        "title": title,
        "text": text,
        "content_type": content_type,
    }
