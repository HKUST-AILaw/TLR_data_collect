"""Figure 4: policies world map with instrument markers (legacy style)."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from tlr_collect.config import FINAL_DIR
from tlr_collect.figure_maps_common import (
    BASE_MAP_BIN,
    BASE_MAP_COLOR,
    BORDER_COLOR,
    COUNT_BIN_COLORS,
    COUNT_BIN_ORDER,
    count_to_bin,
    split_countries,
    to_plotly_country,
    world_base_dataframe,
)

FIGURE_TITLE = "Figure 4. Global Legal AI Policies and Regulations, January–June 2026"
DEFAULT_OUTPUT = FINAL_DIR / "04_policies.png"
logger = logging.getLogger(__name__)

FRAMEWORK_TYPES = [
    "Binding law or regulation",
    "Bill or draft regulation",
    "Court or professional guidance",
    "International or regional framework",
]

MARKER_SYMBOLS = {
    "Binding law or regulation": "circle",
    "Bill or draft regulation": "square",
    "Court or professional guidance": "diamond",
    "International or regional framework": "star",
}

MARKER_COLORS = {
    "Binding law or regulation": "#4A8F5C",
    "Bill or draft regulation": "#C97B63",
    "Court or professional guidance": "#5B7FA6",
    "International or regional framework": "#8B6F9E",
}

BORDER_WIDTH_BASE = 0.55
BORDER_WIDTH_DATA = 0.75

EU_MEMBERS = [
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark",
    "Estonia", "Finland", "France", "Germany", "Greece", "Hungary", "Ireland", "Italy",
    "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal",
    "Romania", "Slovakia", "Slovenia", "Spain", "Sweden",
]

CENTROIDS: dict[str, tuple[float, float]] = {
    "United States": (39.8, -98.6),
    "Vietnam": (14.1, 108.3),
    "Saudi Arabia": (23.9, 45.1),
    "Germany": (51.2, 10.5),
    "Brazil": (-14.2, -51.9),
    "United Kingdom": (55.4, -3.4),
    "Kenya": (-0.02, 37.9),
    "India": (20.6, 78.9),
    "Egypt": (26.8, 30.8),
    "Indonesia": (-0.8, 113.9),
    "Netherlands": (52.1, 5.3),
    "South Korea": (35.9, 127.8),
    "Japan": (36.2, 138.3),
    "Nigeria": (9.1, 8.7),
    "Turkey": (39.0, 35.2),
    "Russia": (61.5, 105.3),
    "Spain": (40.5, -3.7),
    "China": (35.9, 104.2),
    "Ireland": (53.4, -8.2),
    "France": (46.2, 2.2),
    "European Union": (50.8, 4.4),
    "American Samoa": (-14.3, -170.7),
    "Northern Mariana Islands": (15.1, 145.7),
    "U.S. Virgin Islands": (-18.3, -64.9),
    "US Virgin Islands": (-18.3, -64.9),
}

_COURT_BODY = re.compile(
    r"court|judiciary|tribunal|attorney general|prosecutor|ofcom|"
    r"information commissioner|cnil|data protection (?:authority|board|commission)|"
    r"federal trade commission|constitutional court|supreme court|district court",
    re.I,
)
_GUIDANCE_TITLE = re.compile(
    r"\b(?:guidance|guideline|guide to|letter to|inquiry|investigation|lawsuit|"
    r"endorsement|joint statement|code of practice|taskforce|recommendations)\b",
    re.I,
)
_INTERNATIONAL_BODY = re.compile(
    r"european (?:union|commission|data protection board|insurance)|"
    r"\beu\b|oecd|unesco|council of europe|unctad",
    re.I,
)


def classify_framework(row: pd.Series) -> str:
    title = str(row.get("title") or "")
    country = str(row.get("country_or_region") or "")
    body = str(row.get("issuing_body") or "")
    status = str(row.get("policy_status") or "").strip().lower()
    binding = str(row.get("binding") or "").strip().lower()
    instrument = str(row.get("instrument_type") or "").strip().lower()
    title_l = title.lower()
    countries = split_countries(country)

    if len(countries) > 1 or country.strip().lower() == "european union":
        return "International or regional framework"
    if _INTERNATIONAL_BODY.search(body):
        return "International or regional framework"
    if "lawsuit" in title_l or _COURT_BODY.search(body):
        if status not in {"under deliberation", "in consultation", "proposed"}:
            return "Court or professional guidance"
    if instrument in {"professional standard", "judicial guidance", "code of conduct"}:
        return "Court or professional guidance"
    if _GUIDANCE_TITLE.search(title):
        if binding in {"", "no", "partial"} or status in {"under investigation", "under litigation", "adopted", "published"}:
            return "Court or professional guidance"
    if status in {"under deliberation", "in consultation", "proposed"}:
        return "Bill or draft regulation"
    if "bill" in title_l and status != "in force":
        return "Bill or draft regulation"
    return "Binding law or regulation"


def expand_country_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        countries = split_countries(row["country_or_region"])
        if (
            row["framework_type"] == "International or regional framework"
            and len(countries) > 1
            and all(c in EU_MEMBERS for c in countries)
        ):
            countries = EU_MEMBERS
        for country in countries:
            rows.append({"country": to_plotly_country(country), "count": 1})
    if not rows:
        return pd.DataFrame(columns=["country", "count"])
    return pd.DataFrame(rows).groupby("country", as_index=False)["count"].sum().sort_values("count", ascending=False)


def marker_location(row: pd.Series) -> tuple[str, float, float]:
    countries = split_countries(row["country_or_region"])
    if row["framework_type"] == "International or regional framework" and len(countries) > 1:
        label = "European Union" if all(c in EU_MEMBERS for c in countries) else countries[0]
        lat, lon = CENTROIDS.get(label, CENTROIDS["European Union"])
        return label, lat, lon
    if any(c == "United States" for c in countries):
        return "United States", *CENTROIDS["United States"]
    country = countries[0]
    lat, lon = CENTROIDS.get(country, (20.0, 0.0))
    return country, lat, lon


_TYPE_OFFSETS: dict[str, tuple[float, float]] = {
    "Binding law or regulation": (2.2, -1.8),
    "Bill or draft regulation": (2.2, 1.8),
    "Court or professional guidance": (-2.4, 0.0),
    "International or regional framework": (0.0, 2.6),
}


def _marker_offset(framework_type: str, index_in_country: int, total_in_country: int) -> tuple[float, float]:
    if total_in_country <= 1:
        return (0.0, 0.0)
    base_lat, base_lon = _TYPE_OFFSETS.get(framework_type, (0.0, 0.0))
    angle = (2 * math.pi * index_in_country) / total_in_country
    scale = 1.0 + 0.15 * (total_in_country - 2)
    return base_lat * scale * math.cos(angle), base_lon * scale * math.sin(angle)


def prepare_markers(df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        country, lat, lon = marker_location(row)
        records.append(
            {
                "country": to_plotly_country(country),
                "framework_type": row["framework_type"],
                "title": row["title"],
                "lat": lat,
                "lon": lon,
            }
        )
    raw = pd.DataFrame(records)
    grouped = (
        raw.groupby(["country", "framework_type", "lat", "lon"], as_index=False)
        .agg(count=("title", "size"), sample_title=("title", "first"))
        .sort_values(["country", "framework_type"])
    )
    rows: list[dict[str, object]] = []
    for country, sub in grouped.groupby("country", sort=False):
        sub = sub.reset_index(drop=True)
        total = len(sub)
        for i, row in sub.iterrows():
            dlat, dlon = _marker_offset(row["framework_type"], i, total)
            rows.append(
                {
                    "country": row["country"],
                    "framework_type": row["framework_type"],
                    "count": int(row["count"]),
                    "title": row["sample_title"],
                    "lat": row["lat"] + dlat,
                    "lon": row["lon"] + dlon,
                }
            )
    return pd.DataFrame(rows)


def plot_policies_map(df: pd.DataFrame, output: Path | None = None) -> Path:
    work = df.copy()
    if work.empty:
        raise ValueError("No policies to plot.")
    work["framework_type"] = work.apply(classify_framework, axis=1)
    counts = expand_country_counts(work)
    markers = prepare_markers(work)

    out_path = Path(output or DEFAULT_OUTPUT)

    counts = counts.copy()
    counts["country"] = counts["country"].map(to_plotly_country)
    counts["count_bin"] = counts["count"].astype(int).map(count_to_bin)
    base = world_base_dataframe()
    fig = go.Figure()

    if not base.empty:
        base_map = px.choropleth(
            base,
            locations="country",
            locationmode="country names",
            color="count_bin",
            color_discrete_map={BASE_MAP_BIN: BASE_MAP_COLOR},
        )
        fig.add_trace(base_map.data[0])
        fig.data[-1].showlegend = False
        fig.data[-1].hoverinfo = "skip"
        fig.data[-1].marker.line.color = BORDER_COLOR
        fig.data[-1].marker.line.width = BORDER_WIDTH_BASE

    data_map = px.choropleth(
        counts,
        locations="country",
        locationmode="country names",
        color="count_bin",
        category_orders={"count_bin": COUNT_BIN_ORDER},
        color_discrete_map=COUNT_BIN_COLORS,
        hover_name="country",
        hover_data={"count": True, "count_bin": False},
        labels={"count_bin": "Number of policies"},
    )
    for trace in data_map.data:
        trace.showlegend = False
        trace.marker.line.color = BORDER_COLOR
        trace.marker.line.width = BORDER_WIDTH_DATA
        fig.add_trace(trace)

    if not base.empty:
        fig.add_trace(
            go.Choropleth(
                locations=base["country"],
                locationmode="country names",
                z=[0] * len(base),
                colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                showscale=False,
                hoverinfo="skip",
                marker_line_color=BORDER_COLOR,
                marker_line_width=BORDER_WIDTH_DATA,
            )
        )

    for framework in FRAMEWORK_TYPES:
        sub = markers[markers["framework_type"] == framework]
        if sub.empty:
            continue
        hover = [
            f"{row['country']}<br>{row['framework_type']}<br>Policies: {int(row['count'])}<br>{row['title']}"
            for _, row in sub.iterrows()
        ]
        fig.add_trace(
            go.Scattergeo(
                lat=sub["lat"],
                lon=sub["lon"],
                mode="markers",
                name=framework,
                legendgroup="instrument",
                legendgrouptitle_text="Policy instrument type",
                marker=dict(
                    symbol=MARKER_SYMBOLS[framework],
                    size=11,
                    color=MARKER_COLORS[framework],
                    opacity=0.96,
                    line=dict(width=1.0, color="#FFFFFF"),
                ),
                hovertext=hover,
                hoverinfo="text",
            )
        )

    y0 = 0.02
    for i, bin_label in enumerate(COUNT_BIN_ORDER):
        fig.add_shape(
            type="rect",
            xref="paper",
            yref="paper",
            x0=0.02,
            x1=0.045,
            y0=y0 + i * 0.038,
            y1=y0 + i * 0.038 + 0.028,
            fillcolor=COUNT_BIN_COLORS[bin_label],
            line=dict(color="#666666", width=0.5),
            layer="above",
        )
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.05,
            y=y0 + i * 0.038 + 0.014,
            text=bin_label,
            showarrow=False,
            xanchor="left",
            font=dict(size=9, color="#333333"),
        )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.02,
        y=y0 + len(COUNT_BIN_ORDER) * 0.038 + 0.01,
        text="Number of policies",
        showarrow=False,
        xanchor="left",
        font=dict(size=10, color="#222222"),
    )

    fig.update_layout(
        title=dict(
            text=FIGURE_TITLE,
            x=0.02,
            xanchor="left",
            font=dict(size=15, color="#222222", family="Arial, Helvetica, sans-serif"),
        ),
        font=dict(family="Arial, Helvetica, sans-serif", size=10, color="#333333"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor="#9A9A9A",
            coastlinewidth=0.6,
            showland=True,
            landcolor=BASE_MAP_COLOR,
            showcountries=True,
            countrycolor=BORDER_COLOR,
            countrywidth=0.8,
            projection_type="natural earth",
            bgcolor="white",
            lakecolor="white",
            oceancolor="white",
            subunitcolor=BORDER_COLOR,
            subunitwidth=0.4,
        ),
        legend=dict(
            orientation="v",
            yanchor="bottom",
            y=0.02,
            xanchor="right",
            x=0.98,
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#BBBBBB",
            borderwidth=1,
            font=dict(size=9),
            tracegroupgap=8,
            itemsizing="constant",
        ),
        margin=dict(l=10, r=10, t=60, b=10),
        height=620,
        width=1200,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(out_path), width=1200, height=620, scale=2)
    logger.info("Figure → %s", out_path)
    return out_path
