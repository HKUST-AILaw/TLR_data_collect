"""Figure 2: products world map (legacy style)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from tlr_collect.config import FINAL_DIR
from tlr_collect.figure_maps_common import (
    BASE_MAP_BIN,
    BASE_MAP_COLOR,
    COUNT_BIN_COLORS,
    COUNT_BIN_ORDER,
    count_to_bin,
    iso_or_name_to_country,
    to_plotly_country,
    world_base_dataframe,
)

FIGURE_TITLE = "Figure 2. Legal AI Products by Developer Headquarters, January–June 2026"
DEFAULT_OUTPUT = FINAL_DIR / "02_legal_ai_products.png"
logger = logging.getLogger(__name__)


def _is_filled(val: object) -> bool:
    text = str(val or "").strip()
    return bool(text) and text.lower() not in {"nan", "none", "null"}


def prepare_products(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["product_name"] = work.get("product_name", pd.Series(dtype=str)).astype(str).str.strip()
    work["company"] = work.get("company", pd.Series(dtype=str)).astype(str).str.strip()
    work["headquarters_country"] = work.get("headquarters_country", pd.Series(dtype=str)).astype(str).str.strip()

    valid = work[work["product_name"].map(_is_filled) & work["headquarters_country"].map(_is_filled)].copy()
    if valid.empty:
        return valid

    valid["launch_date"] = pd.to_datetime(valid.get("launch_date"), errors="coerce")
    valid["_dedupe_key"] = valid["product_name"].str.lower() + "|" + valid["company"].str.lower()
    valid = valid.sort_values(["launch_date", "product_id"], ascending=[False, True], na_position="last")
    valid = valid.drop_duplicates(subset="_dedupe_key", keep="first").drop(columns="_dedupe_key")
    valid["country"] = valid["headquarters_country"].map(iso_or_name_to_country).map(to_plotly_country)
    return valid[valid["country"] != "Unknown"].copy()


def country_counts(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["country", "count"])
    return (
        df.groupby("country", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
    )


def plot_products_map(df: pd.DataFrame, output: Path | None = None) -> Path:
    products = prepare_products(df)
    counts = country_counts(products)
    if counts.empty:
        raise ValueError("No mappable products: need product_name and headquarters_country.")

    out_path = Path(output or DEFAULT_OUTPUT)

    counts = counts.copy()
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
        fig.data[-1].marker.line.width = 0.25
        fig.data[-1].marker.line.color = "#AAAAAA"

    data_map = px.choropleth(
        counts,
        locations="country",
        locationmode="country names",
        color="count_bin",
        category_orders={"count_bin": COUNT_BIN_ORDER},
        color_discrete_map=COUNT_BIN_COLORS,
        hover_name="country",
        hover_data={"count": True, "count_bin": False},
        labels={"count_bin": "Number of products"},
    )
    for trace in data_map.data:
        trace.showlegend = False
        trace.marker.line.width = 0.35
        trace.marker.line.color = "#666666"
        fig.add_trace(trace)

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
        text="Number of products",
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
            coastlinecolor="#CCCCCC",
            showland=True,
            landcolor=BASE_MAP_COLOR,
            showcountries=True,
            countrycolor="#B8B8B8",
            countrywidth=0.4,
            projection_type="natural earth",
            bgcolor="white",
            lakecolor="white",
            oceancolor="white",
        ),
        margin=dict(l=10, r=10, t=60, b=10),
        height=620,
        width=1200,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(out_path), width=1200, height=620, scale=2)
    logger.info("Figure → %s", out_path)
    return out_path
