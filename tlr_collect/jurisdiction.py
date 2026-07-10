"""Jurisdiction codes aligned with pillar1-app (ISO 3166-1 alpha-2 + EU/GLOBAL/UNKNOWN)."""

from __future__ import annotations

from tlr_collect.iso3166_alpha2 import ALL_JURISDICTION_CODES, ISO3166_ALPHA2, SPECIAL_JURISDICTION_CODES

CANONICAL_JURISDICTIONS: tuple[str, ...] = (
    "United States of America",
    "China",
    "Hong Kong",
    "United Kingdom",
    "European Union",
    "Brazil",
    "Australia",
    "Canada",
    "India",
    "Japan",
    "South Korea",
    "Singapore",
    "Russia",
    "France",
    "Germany",
    "Indonesia",
    "Sweden",
    "South Africa",
    "Greenland",
    "Mexico",
    "Italy",
    "Spain",
    "Netherlands",
    "Switzerland",
    "New Zealand",
    "Malaysia",
    "Thailand",
    "Taiwan",
    "Israel",
    "United Arab Emirates",
    "Saudi Arabia",
    "Turkey",
    "Poland",
    "Norway",
    "Denmark",
    "Finland",
    "Ireland",
    "Belgium",
    "Austria",
    "Portugal",
    "Argentina",
    "Colombia",
    "Chile",
    "Egypt",
    "Nigeria",
    "Kenya",
    "Pakistan",
    "Philippines",
    "Vietnam",
)

_CANONICAL_NAME_TO_CODE: dict[str, str] = {
    "United States of America": "US",
    "China": "CN",
    "Hong Kong": "HK",
    "United Kingdom": "GB",
    "European Union": "EU",
    "Brazil": "BR",
    "Australia": "AU",
    "Canada": "CA",
    "India": "IN",
    "Japan": "JP",
    "South Korea": "KR",
    "Singapore": "SG",
    "Russia": "RU",
    "France": "FR",
    "Germany": "DE",
    "Indonesia": "ID",
    "Sweden": "SE",
    "South Africa": "ZA",
    "Greenland": "GL",
    "Mexico": "MX",
    "Italy": "IT",
    "Spain": "ES",
    "Netherlands": "NL",
    "Switzerland": "CH",
    "New Zealand": "NZ",
    "Malaysia": "MY",
    "Thailand": "TH",
    "Taiwan": "TW",
    "Israel": "IL",
    "United Arab Emirates": "AE",
    "Saudi Arabia": "SA",
    "Turkey": "TR",
    "Poland": "PL",
    "Norway": "NO",
    "Denmark": "DK",
    "Finland": "FI",
    "Ireland": "IE",
    "Belgium": "BE",
    "Austria": "AT",
    "Portugal": "PT",
    "Argentina": "AR",
    "Colombia": "CO",
    "Chile": "CL",
    "Egypt": "EG",
    "Nigeria": "NG",
    "Kenya": "KE",
    "Pakistan": "PK",
    "Philippines": "PH",
    "Vietnam": "VN",
    "North Korea": "KP",
    "Global": "GLOBAL",
    "Unknown": "UNKNOWN",
}

JURISDICTION_ALIASES: dict[str, str] = {
    "us": "US",
    "usa": "US",
    "u.s.": "US",
    "u.s.a.": "US",
    "united states": "US",
    "united states of america": "US",
    "america": "US",
    "mainland china": "CN",
    "prc": "CN",
    "people's republic of china": "CN",
    "peoples republic of china": "CN",
    "中国": "CN",
    "内地": "CN",
    "china": "CN",
    "hk": "HK",
    "hksar": "HK",
    "香港": "HK",
    "hong kong": "HK",
    "hong kong sar": "HK",
    "中国香港": "HK",
    "uk": "GB",
    "u.k.": "GB",
    "britain": "GB",
    "great britain": "GB",
    "england": "GB",
    "united kingdom": "GB",
    "eu": "EU",
    "europe": "EU",
    "european union": "EU",
    "rok": "KR",
    "korea": "KR",
    "south korea": "KR",
    "republic of korea": "KR",
    "dprk": "KP",
    "north korea": "KP",
    "uae": "AE",
    "emirates": "AE",
    "united arab emirates": "AE",
    "russian federation": "RU",
    "russia": "RU",
    "viet nam": "VN",
    "global": "GLOBAL",
    "worldwide": "GLOBAL",
    "international": "GLOBAL",
    "unknown": "UNKNOWN",
}

_NAME_BY_LOWER = {name.lower(): name for name in ALL_JURISDICTION_CODES.values()}
for name, code in _CANONICAL_NAME_TO_CODE.items():
    _NAME_BY_LOWER.setdefault(name.lower(), ALL_JURISDICTION_CODES.get(code, name))

_CODE_BY_NAME_LOWER = {name.lower(): code for code, name in ALL_JURISDICTION_CODES.items()}
_CODE_BY_NAME_LOWER.update({name.lower(): code for name, code in _CANONICAL_NAME_TO_CODE.items()})


def jurisdiction_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    normalized = str(code).strip().upper()
    return ALL_JURISDICTION_CODES.get(normalized, normalized)


def jurisdiction_prompt_list() -> str:
    lines = [f"{code}: {name}" for code, name in sorted(ISO3166_ALPHA2.items())]
    for code, name in sorted(SPECIAL_JURISDICTION_CODES.items()):
        if code == "UNKNOWN":
            lines.append(f"{code}: {name} (use when jurisdiction is present but cannot be mapped)")
        else:
            lines.append(f"{code}: {name}")
    return "\n".join(lines)


def normalize_jurisdiction(value: str | None, *, unknown_fallback: bool = True) -> str | None:
    if not value:
        return None

    cleaned = " ".join(str(value).strip().split())
    if not cleaned:
        return None

    upper = cleaned.upper()
    if upper in ALL_JURISDICTION_CODES:
        return upper

    alias_code = JURISDICTION_ALIASES.get(cleaned.lower())
    if alias_code:
        return alias_code

    canonical_code = _CANONICAL_NAME_TO_CODE.get(cleaned)
    if canonical_code:
        return canonical_code

    canonical = _NAME_BY_LOWER.get(cleaned.lower())
    if canonical:
        code = _CODE_BY_NAME_LOWER.get(canonical.lower())
        if code:
            return code

    name_code = _CODE_BY_NAME_LOWER.get(cleaned.lower())
    if name_code:
        return name_code

    if unknown_fallback:
        return "UNKNOWN"
    return None


def is_known_jurisdiction_code(code: str | None) -> bool:
    if not code:
        return False
    return str(code).strip().upper() in ALL_JURISDICTION_CODES
