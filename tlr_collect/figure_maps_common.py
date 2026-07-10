"""Shared choropleth map helpers (migrated from legacy analyze_and_plot_* scripts)."""
from __future__ import annotations

try:
    import pycountry
except ImportError:  # pragma: no cover
    pycountry = None

import pandas as pd

COUNT_BIN_ORDER = ["1", "2", "3–4", "5–6", "7–10", "11+"]
COUNT_BIN_COLORS = {
    "1": "#F0F6FC",
    "2": "#D4E4F2",
    "3–4": "#B3D0E6",
    "5–6": "#8CB4D9",
    "7–10": "#5A94C4",
    "11+": "#2B5F8A",
}
BASE_MAP_COLOR = "#ECECEC"
BASE_MAP_BIN = "_base"
BORDER_COLOR = "#3A3A3A"

PLOTLY_COUNTRY_NAMES = {
    "United States of America": "United States",
    "Russian Federation": "Russia",
    "Korea, Republic of": "South Korea",
    "Korea, Democratic People's Republic of": "North Korea",
    "Iran, Islamic Republic of": "Iran",
    "Venezuela, Bolivarian Republic of": "Venezuela",
    "Viet Nam": "Vietnam",
    "Türkiye": "Turkey",
    "Czechia": "Czech Republic",
    "Taiwan, Province of China": "Taiwan",
    "Bolivia, Plurinational State of": "Bolivia",
    "Tanzania, United Republic of": "Tanzania",
    "Micronesia, Federated States of": "Micronesia",
    "Moldova, Republic of": "Moldova",
    "Lao People's Democratic Republic": "Laos",
    "Syrian Arab Republic": "Syria",
    "North Macedonia": "Macedonia",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
}

COUNTRY_ALIASES = {
    "turkiye": "Turkey",
    "republic of korea": "South Korea",
    "korea": "South Korea",
    "russia": "Russia",
    "china": "China",
    "united states of america": "United States",
    "usa": "United States",
    "us": "United States",
    "uk": "United Kingdom",
    "gb": "United Kingdom",
    "vietnam": "Vietnam",
    "netherlands": "Netherlands",
    "germany": "Germany",
    "france": "France",
    "spain": "Spain",
    "brazil": "Brazil",
    "india": "India",
    "japan": "Japan",
    "kenya": "Kenya",
    "egypt": "Egypt",
    "indonesia": "Indonesia",
    "saudi arabia": "Saudi Arabia",
    "nigeria": "Nigeria",
    "ireland": "Ireland",
    "canada": "Canada",
    "ca": "Canada",
    "sweden": "Sweden",
    "se": "Sweden",
    "australia": "Australia",
    "au": "Australia",
    "singapore": "Singapore",
    "sg": "Singapore",
    "switzerland": "Switzerland",
    "ch": "Switzerland",
    "israel": "Israel",
    "il": "Israel",
}


def normalize_country_name(raw: str) -> str:
    text = " ".join(str(raw or "").strip().split())
    if not text:
        return "Unknown"
    key = text.lower()
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]
    if key == "czechia":
        return "Czech Republic"
    return text


def iso_or_name_to_country(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return "Unknown"
    if len(text) == 2 and text.isalpha() and pycountry is not None:
        match = pycountry.countries.get(alpha_2=text.upper())
        if match is not None:
            return PLOTLY_COUNTRY_NAMES.get(match.name, match.name)
    if len(text) == 3 and text.isalpha() and pycountry is not None:
        match = pycountry.countries.get(alpha_3=text.upper())
        if match is not None:
            return PLOTLY_COUNTRY_NAMES.get(match.name, match.name)
    return normalize_country_name(text)


def to_plotly_country(name: str) -> str:
    text = normalize_country_name(name)
    return PLOTLY_COUNTRY_NAMES.get(text, text)


def split_countries(raw: str) -> list[str]:
    text = str(raw or "").strip()
    if not text:
        return ["Unknown"]
    if ";" in text:
        parts = [normalize_country_name(p.strip()) for p in text.split(";")]
        return [p for p in parts if p]
    return [normalize_country_name(text)]


def count_to_bin(count: int) -> str:
    if count <= 1:
        return "1"
    if count == 2:
        return "2"
    if count <= 4:
        return "3–4"
    if count <= 6:
        return "5–6"
    if count <= 10:
        return "7–10"
    return "11+"


def world_base_dataframe() -> pd.DataFrame:
    if pycountry is None:
        return pd.DataFrame(columns=["country", "count_bin"])
    countries = sorted({to_plotly_country(c.name) for c in pycountry.countries})
    return pd.DataFrame({"country": countries, "count_bin": BASE_MAP_BIN})
