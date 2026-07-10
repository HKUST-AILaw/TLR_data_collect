from __future__ import annotations

from typing import Any

# TLR publication_date: propose / adopt / sign / file / rule (earliest matching stage).
_PUBLICATION_ACTION_ORDER = (
    "introduction",
    "drafting",
    "announcement",
    "consultation opened",
    "proposed",
    "submitted",
    "filing",
    "passage",
    "adoption",
    "signing",
    "release",
    "publication",
    "published",
    "ruling",
    "judgment",
    "verdict",
    "order",
    "injunction",
    "opinion",
    "appeal",
)

# TLR effective_date: only true entry-into-force stages (not court rulings).
_EFFECTIVE_ACTION_TYPES = frozenset(
    {
        "implementation",
        "in force with grace period",
        "in force",
        "entered into force",
        "enforcement",
    }
)

# Litigation-only stages — use for publication_date when no earlier legislative stage exists.
_LITIGATION_PUBLICATION_ACTIONS = frozenset(
    {
        "filing",
        "ruling",
        "judgment",
        "verdict",
        "order",
        "injunction",
        "opinion",
        "appeal",
    }
)


def _date_key(date_str: str) -> str:
    return (date_str or "")[:10]


def _action_type(event: dict[str, Any]) -> str:
    return str(event.get("action_type") or "").strip().lower()


def pick_publication_date(events: list[dict[str, Any]]) -> str:
    for action in _PUBLICATION_ACTION_ORDER:
        dates = sorted(
            _date_key(e.get("date") or "")
            for e in events
            if _action_type(e) == action and e.get("date")
        )
        if dates:
            return dates[0]
    # Any dated event as last resort (never DPA catalog publication_date).
    dated = sorted(_date_key(e.get("date") or "") for e in events if e.get("date"))
    return dated[0] if dated else ""


def pick_effective_date(events: list[dict[str, Any]]) -> str:
    dates = sorted(
        _date_key(e.get("date") or "")
        for e in events
        if _action_type(e) in _EFFECTIVE_ACTION_TYPES and e.get("date")
    )
    return dates[0] if dates else ""


def pick_policy_status(events: list[dict[str, Any]]) -> str:
    if not events:
        return ""
    dated = sorted(
        events,
        key=lambda e: (_date_key(e.get("date") or ""), str(e.get("event_url") or "")),
    )
    latest = dated[-1]
    return str(latest.get("status") or "").strip()


def pick_publication_event(
    events: list[dict[str, Any]],
    publication_date: str = "",
) -> dict[str, Any] | None:
    """Return the timeline event that best matches TLR publication_date."""
    if not events:
        return None

    pub = _date_key(publication_date)
    if pub:
        matches = [e for e in events if _date_key(e.get("date") or "") == pub]
        if matches:
            for action in _PUBLICATION_ACTION_ORDER:
                for event in matches:
                    if _action_type(event) == action:
                        return event
            return matches[0]

    for action in _PUBLICATION_ACTION_ORDER:
        dated = sorted(
            (e for e in events if _action_type(e) == action and e.get("date")),
            key=lambda e: _date_key(e.get("date") or ""),
        )
        if dated:
            return dated[0]

    dated = sorted(events, key=lambda e: _date_key(e.get("date") or ""))
    return dated[0] if dated else None


def pick_effective_event(
    events: list[dict[str, Any]],
    effective_date: str = "",
) -> dict[str, Any] | None:
    if not events or not effective_date:
        return None
    eff = _date_key(effective_date)
    matches = [
        e
        for e in events
        if _date_key(e.get("date") or "") == eff and _action_type(e) in _EFFECTIVE_ACTION_TYPES
    ]
    if matches:
        return matches[0]
    matches = [e for e in events if _date_key(e.get("date") or "") == eff]
    return matches[0] if matches else None


def pick_dates_from_timeline(events: list[dict[str, Any]]) -> dict[str, str]:
    """Derive TLR publication_date, effective_date, policy_status from timeline events."""
    publication_date = pick_publication_date(events)
    effective_date = pick_effective_date(events)
    policy_status = pick_policy_status(events)

    actions = {_action_type(e) for e in events if e.get("date")}
    litigation_only = actions and actions <= _LITIGATION_PUBLICATION_ACTIONS
    if litigation_only and publication_date and not effective_date:
        # Court / litigation interventions: ruling date is publication, not effective.
        pass
    elif publication_date and effective_date and effective_date < publication_date:
        # Mis-assigned event.date fallback — drop effective unless true implementation exists.
        if not any(_action_type(e) in _EFFECTIVE_ACTION_TYPES for e in events):
            effective_date = ""

    return {
        "publication_date": publication_date,
        "effective_date": effective_date,
        "policy_status": policy_status,
    }


def needs_llm_date_review(publication_date: str, effective_date: str, events: list[dict[str, Any]]) -> bool:
    """True when rule-based dates look ambiguous and LLM should arbitrate."""
    if not events:
        return False
    if effective_date and publication_date and effective_date < publication_date:
        return True
    if not publication_date:
        return True
    actions = {_action_type(e) for e in events if _action_type(e)}
    known = set(_PUBLICATION_ACTION_ORDER) | _EFFECTIVE_ACTION_TYPES
    if actions - known:
        return True
    return False


def format_timeline_for_llm(events: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for event in sorted(events, key=lambda e: _date_key(e.get("date") or "")):
        parts = [
            str(event.get("date") or "").strip(),
            str(event.get("action_type") or "").strip(),
            str(event.get("status") or "").strip(),
        ]
        desc = str(event.get("description") or "").strip()
        line = " | ".join(p for p in parts if p)
        if desc:
            line += f" — {desc[:300]}"
        if line:
            lines.append(line)
    return "\n".join(lines)
