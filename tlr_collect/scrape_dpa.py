from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from tlr_collect.config import DPA_AUTH_API_BASE, DPA_AUTH_TOKEN
from tlr_collect.policy_dates import pick_publication_event

logger = logging.getLogger(__name__)

_DPA_BASE = "https://digitalpolicyalert.org"
_USER_AGENT = "TLR-research/1.0"
_DATE_FMTS = ("%d %b %Y", "%d %B %Y")

_OVERVIEW_DESC_SEL = (
    "#overview > div.grid.gap-4.lg\\:gap-8.grid-cols-2.border-b.border-line-secondary.mt-5.pb-5 "
    "> div.col-start-1.col-end-3.lg\\:col-end-2 > div > p"
)
_OVERVIEW_SOURCE_SEL = (
    "#overview > div.grid.gap-4.lg\\:gap-8.grid-cols-2.border-b.border-line-secondary.mt-5.pb-5 "
    "> div.col-start-1.col-end-3.lg\\:col-end-2 > div > a"
)


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update(_default_headers())
    return session


def _default_headers() -> dict[str, str]:
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "application/json, text/html, */*",
    }
    if DPA_AUTH_TOKEN:
        headers["Authorization"] = f"Bearer {DPA_AUTH_TOKEN}"
    return headers


def _event_slug_from_url(event_url: str) -> str:
    match = re.search(r"/event/([^/?#]+)", event_url, flags=re.I)
    return match.group(1) if match else ""


def _source_url_from_api_payload(data: dict[str, Any]) -> str:
    source = data.get("source")
    href = ""
    if isinstance(source, dict):
        href = str(source.get("url") or source.get("link") or "").strip()
    elif isinstance(source, str):
        href = source.strip()
    return href if _is_official_href(href) else ""


def fetch_event_via_auth_api(
    event_url: str,
    *,
    session: requests.Session,
) -> dict[str, str]:
    """Fetch full description and source via logged-in DPA web API."""
    out = {"description": "", "source_url": ""}
    if not DPA_AUTH_TOKEN:
        return out

    slug = _event_slug_from_url(event_url)
    if not slug:
        return out

    api_url = f"{DPA_AUTH_API_BASE.rstrip('/')}/dpa/event/{slug}/"
    try:
        resp = session.get(api_url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        logger.debug("DPA auth API event fetch failed %s: %s", slug, exc)
        return out

    if not isinstance(data, dict):
        return out

    out["description"] = str(data.get("description") or "").strip()
    out["source_url"] = _source_url_from_api_payload(data)
    return out


def _scrape_event_page_html(event_url: str, *, session: requests.Session) -> dict[str, str]:
    out = {"description": "", "source_url": ""}
    try:
        resp = session.get(event_url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.debug("Event page fetch failed %s: %s", event_url, exc)
        return out

    soup = BeautifulSoup(resp.text, "html.parser")
    desc = soup.select_one(_OVERVIEW_DESC_SEL)
    if desc:
        out["description"] = desc.get_text(" ", strip=True)
    else:
        fallback = soup.select_one("#overview p")
        if fallback:
            out["description"] = fallback.get_text(" ", strip=True)

    for selector in (_OVERVIEW_SOURCE_SEL, "a.mt-2.text-font-blue", "#overview a.text-font-blue"):
        for link in soup.select(selector):
            href = _abs_url(link.get("href", ""))
            if _is_official_href(href):
                out["source_url"] = href
                break
        if out["source_url"]:
            break

    return out


def parse_dpa_display_date(text: str) -> str:
    """Convert DPA header dates like '26 Mar 2026' to ISO YYYY-MM-DD."""
    raw = (text or "").strip()
    if not raw:
        return ""
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw[:10]):
        return raw[:10]
    return ""


def _abs_url(href: str) -> str:
    href = (href or "").strip()
    if not href:
        return ""
    if href.startswith("http"):
        return href
    return urljoin(_DPA_BASE, href)


def _is_official_href(href: str) -> bool:
    url = (href or "").strip().lower()
    if not url or url.startswith("mailto:"):
        return False
    if "digitalpolicyalert.org" in url:
        return False
    return True


def scrape_event_page(event_url: str, *, session: requests.Session | None = None) -> dict[str, str]:
    """Fetch description and official source link from DPA (API if authed, else HTML)."""
    sess = session or _session()
    api_out = fetch_event_via_auth_api(event_url, session=sess)
    if api_out.get("description") and api_out.get("source_url"):
        return api_out

    html_out = _scrape_event_page_html(event_url, session=sess)
    if not api_out.get("description"):
        return html_out

    # Auth API may return description without source (or vice versa).
    return {
        "description": api_out["description"],
        "source_url": api_out.get("source_url") or html_out.get("source_url", ""),
    }


def scrape_event_description(event_url: str, *, session: requests.Session | None = None) -> str:
    return scrape_event_page(event_url, session=session)["description"]


def scrape_intervention_timeline(
    intervention_url: str,
    *,
    fetch_descriptions: bool = False,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Scrape DPA intervention page timeline blocks."""
    sess = session or _session()
    url = _abs_url(intervention_url)
    try:
        resp = sess.get(url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Intervention scrape failed %s: %s", url, exc)
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    blocks = soup.select("#timeline > div > div > div")
    events: list[dict[str, Any]] = []

    for block in blocks:
        header = block.select_one("header")
        display_date = header.get_text(strip=True) if header else ""
        iso_date = parse_dpa_display_date(display_date)

        link_el = block.select_one("a")
        event_url = _abs_url(link_el.get("href", "")) if link_el else ""

        status_el = block.select_one(
            "div.flex-grow.flex.pb-2.flex-col.lg\\:flex-row "
            "> div.mr-1.w-15.flex-shrink-0.flex.flex-col.pb-2.lg\\:pb-0 > span"
        )
        status = status_el.get_text(strip=True) if status_el else ""

        action_el = block.select_one(".grid > div:nth-child(2) > span:nth-of-type(2)")
        action_type = action_el.get_text(strip=True) if action_el else ""

        source_el = block.select_one("a.mt-2.text-font-blue")
        source_url = _abs_url(source_el.get("href", "")) if source_el else ""

        event: dict[str, Any] = {
            "date": iso_date,
            "display_date": display_date,
            "status": status,
            "action_type": action_type,
            "event_url": event_url,
            "source_url": source_url if _is_official_href(source_url) else "",
            "description": "",
        }
        events.append(event)

    if fetch_descriptions:
        for event in events:
            if not event.get("event_url"):
                continue
            page = scrape_event_page(event["event_url"], session=sess)
            event["description"] = page["description"]
            if not event.get("source_url") and page.get("source_url"):
                event["source_url"] = page["source_url"]
            time.sleep(0.2)

    return events


def pick_official_source_url(
    events: list[dict[str, Any]],
    *,
    publication_date: str = "",
) -> str:
    """Prefer the official link on the publication_date timeline event."""
    pub_event = pick_publication_event(events, publication_date)
    if pub_event:
        if pub_event.get("source_url"):
            return str(pub_event["source_url"])
        if pub_event.get("event_url"):
            page = scrape_event_page(str(pub_event["event_url"]))
            if page.get("source_url"):
                return page["source_url"]

    for event in reversed(events):
        if event.get("source_url"):
            return str(event["source_url"])
    return ""


def pick_description(
    events: list[dict[str, Any]],
    *,
    publication_date: str = "",
) -> str:
    """Use the publication_date timeline event description for TLR summary stub."""
    pub_event = pick_publication_event(events, publication_date)
    if pub_event and pub_event.get("description"):
        return str(pub_event["description"]).strip()

    dated = [e for e in events if e.get("description")]
    if not dated:
        return ""
    dated.sort(key=lambda e: (e.get("date") or "", e.get("event_url") or ""))
    return str(dated[-1]["description"]).strip()


def intervention_url_from_row(official_url: str) -> str:
    url = (official_url or "").strip()
    if "/change/" in url:
        return url
    if "/event/" in url:
        return url.replace("/event/", "/change/", 1)
    return url
