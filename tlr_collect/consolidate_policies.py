from __future__ import annotations

import logging
import time
from typing import Any

import requests

from tlr_collect.config import DATE_END, DATE_START, DPA_API_BASE, DPA_API_KEY
from tlr_collect.policy_dates import pick_dates_from_timeline

logger = logging.getLogger(__name__)

_DPA_EVENTS_URL = f"{DPA_API_BASE.rstrip('/')}/dpa/events/"


def _date_key(date_str: str) -> str:
    return (date_str or "")[:10]


def _in_window(date_str: str) -> bool:
    d = _date_key(date_str)
    if not d:
        return False
    return DATE_START <= d <= DATE_END


def _qualifies_2026_h1(events: list[dict[str, Any]], publication_date: str, effective_date: str) -> bool:
    if _in_window(publication_date) or _in_window(effective_date):
        return True
    return any(_in_window(e.get("date") or "") for e in events)


def _intervention_key(event: dict[str, Any]) -> str | None:
    intervention_id = event.get("intervention_id")
    if intervention_id is not None and str(intervention_id).strip() != "":
        return f"id:{intervention_id}"
    title = (event.get("intervention_title") or "").strip()
    if title:
        return f"title:{title}"
    return None


def _fetch_events_by_intervention_title(title: str, *, limit: int = 100) -> list[dict[str, Any]]:
    if not DPA_API_KEY or not title:
        return []

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"APIKey {DPA_API_KEY}",
    }
    body = {
        "limit": limit,
        "offset": 0,
        "sorting": "date,id",
        "request_data": {"query": title},
    }
    for attempt in range(3):
        try:
            resp = requests.post(_DPA_EVENTS_URL, headers=headers, json=body, timeout=60)
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.RequestException as exc:
            if attempt == 2:
                logger.warning("Failed to expand intervention %r: %s", title[:80], exc)
                return []
            time.sleep(2 * (attempt + 1))
    else:
        return []

    if isinstance(data, list):
        return data
    return data.get("results", data.get("events", []))


def expand_intervention_timelines(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-query DPA so each intervention includes its full event timeline."""
    if not items:
        return []

    titles: dict[str, str] = {}
    for item in items:
        key = _intervention_key(item)
        if not key:
            continue
        title = (item.get("intervention_title") or "").strip()
        if title:
            titles[key] = title

    by_id: dict[int, dict[str, Any]] = {}
    for key, title in titles.items():
        siblings = _fetch_events_by_intervention_title(title)
        time.sleep(0.3)
        target_id = key.split(":", 1)[1] if key.startswith("id:") else None
        for event in siblings:
            if target_id is not None and str(event.get("intervention_id")) != target_id:
                continue
            event_id = event.get("id")
            if event_id is not None:
                by_id[int(event_id)] = event

    for item in items:
        event_id = item.get("id")
        if event_id is not None:
            by_id[int(event_id)] = item
        elif _intervention_key(item) is None:
            by_id.setdefault(id(item), item)

    return list(by_id.values())


def consolidate_dpa_events(
    items: list[dict[str, Any]],
    *,
    expand_timelines: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge intervention timeline events and drop records outside 2026 H1."""
    if expand_timelines:
        items = expand_intervention_timelines(items)

    groups: dict[str, list[dict[str, Any]]] = {}
    orphans: list[dict[str, Any]] = []

    for item in items:
        key = _intervention_key(item)
        if key is None:
            orphans.append(item)
            continue
        groups.setdefault(key, []).append(item)

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for key, events in groups.items():
        events = sorted(events, key=lambda e: (_date_key(e.get("date") or ""), e.get("id") or 0))
        picked = pick_dates_from_timeline(events)
        publication_date = picked["publication_date"]
        effective_date = picked["effective_date"]
        latest = events[-1]

        merged = {
            "intervention_key": key,
            "intervention_id": latest.get("intervention_id"),
            "intervention_title": latest.get("intervention_title") or latest.get("title") or "",
            "publication_date": publication_date,
            "effective_date": effective_date,
            "policy_status": picked["policy_status"] or latest.get("status") or "",
            "primary_event": latest,
            "timeline_events": events,
            "timeline_event_ids": [e.get("id") for e in events],
        }

        if _qualifies_2026_h1(events, publication_date, effective_date):
            kept.append(merged)
        else:
            merged["_exclude_reason"] = "outside_2026_h1_after_timeline_merge"
            dropped.append(merged)

    for item in orphans:
        picked = pick_dates_from_timeline([item])
        publication_date = picked["publication_date"] or _date_key(item.get("date") or "")
        effective_date = picked["effective_date"]
        merged = {
            "intervention_key": None,
            "intervention_id": item.get("intervention_id"),
            "intervention_title": item.get("intervention_title") or item.get("title") or "",
            "publication_date": publication_date,
            "effective_date": effective_date,
            "policy_status": picked["policy_status"] or item.get("status") or "",
            "primary_event": item,
            "timeline_events": [item],
            "timeline_event_ids": [item.get("id")],
        }
        if _qualifies_2026_h1([item], publication_date, effective_date):
            kept.append(merged)
        else:
            merged["_exclude_reason"] = "outside_2026_h1_after_timeline_merge"
            dropped.append(merged)

    logger.info(
        "Consolidated %d raw events → %d interventions kept, %d dropped (outside %s–%s)",
        len(items),
        len(kept),
        len(dropped),
        DATE_START,
        DATE_END,
    )
    return kept, dropped
