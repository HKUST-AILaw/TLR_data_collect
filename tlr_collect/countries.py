from __future__ import annotations

from tlr_collect.jurisdiction import (
    is_known_jurisdiction_code,
    jurisdiction_name,
    normalize_jurisdiction,
)

__all__ = [
    "normalize_country",
    "normalize_jurisdiction_code",
    "jurisdiction_name",
    "is_known_jurisdiction_code",
]


def normalize_country(value: str | None) -> str:
    """Normalize to pillar1-style ISO code (US, CN, EU, GLOBAL, UNKNOWN)."""
    code = normalize_jurisdiction(value, unknown_fallback=False)
    return code or ""


def normalize_jurisdiction_code(value: str | None) -> str:
    """Alias used when the field semantically stores a country/region code."""
    return normalize_country(value)
