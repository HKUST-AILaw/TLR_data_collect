"""Figure 1: matplotlib timeline (legacy style)."""
from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from tlr_collect.config import DATE_END, DATE_START, FINAL_DIR
from tlr_collect.fields import EVENT_TYPES

logger = logging.getLogger(__name__)

IMPORTANCE_MAP = {"high": 3, "medium": 2, "low": 1}
IMPORTANCE_SIZE = {3: 420, 2: 260, 1: 120}
MAX_NUMBERED = 12
KEY_PANEL_COLUMNS = 6
KEY_ENTRY_FONTSIZE = 12.5
KEY_HEADING_FONTSIZE = 15.0
CHART_TITLE_FONTSIZE = 15.0
CHART_AXIS_LABEL_FONTSIZE = 13.0
CHART_TICK_FONTSIZE = 12.0

TLR_CALLOUT_KEYWORDS = (
    "hallucinat",
    "citation",
    "court",
    "sanction",
    "unauthorized practice",
    "professional responsibility",
    "false authority",
    "legal observer",
    "judicial",
    "lawyer",
    "attorney",
    "brief",
    "filing",
    "unlicensed",
    "prompt injection",
    "galileu",
    "expert impersonation",
    "misattribution",
    "white paper",
    "bankruptcy",
)

TLR_WEAK_TITLE_HINTS = (
    "elon musk",
    "tom cruise",
    "thai election",
    "matplotlib",
    "tumbler ridge",
    "school shooting",
)

TYPE_COLORS = {
    "Litigation or sanction": "#E45756",
    "Legal AI failure": "#4C78A8",
    "Court or judicial use": "#F58518",
    "Professional guidance": "#54A24B",
    "Industry development": "#B279A2",
    "Institutional deployment": "#72B7B2",
    "Product launch": "#EECA3B",
    "Benchmark or dataset": "#9D755D",
    "Other": "#BAB0AC",
}

DEFAULT_OUTPUT = FINAL_DIR / "01_events.png"


def _parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def _importance_score(row: pd.Series) -> float:
    val = row.get("importance")
    if pd.notna(val) and str(val).strip():
        return float(IMPORTANCE_MAP.get(str(val).strip().lower(), 2))
    tlr = str(row.get("tlr_issue") or "")
    et = str(row.get("event_type") or "")
    score = 1.5
    if any(k in tlr.lower() for k in ("hallucinated", "unauthorized practice", "court sanction", "professional responsibility")):
        score += 1.0
    if et in {"Litigation or sanction", "Court or judicial use", "Legal AI failure"}:
        score += 0.5
    if pd.notna(row.get("verification_status")) and "partially verified" in str(row["verification_status"]).lower():
        score += 0.25
    return min(score, 3.0)


def _spread_y_positions(df: pd.DataFrame) -> pd.Series:
    rng = np.random.default_rng(42)
    y = pd.Series(rng.uniform(0.15, 0.95, size=len(df)), index=df.index, dtype=float)
    for _, group in df.groupby("date_parsed"):
        if len(group) <= 1:
            continue
        idx = group.index
        n = len(idx)
        y.loc[idx] = np.linspace(0.20, 0.90, n) + rng.uniform(-0.02, 0.02, size=n)
    return y


def _tlr_callout_score(row: pd.Series) -> float:
    text = " ".join(str(row.get(c, "") or "") for c in ("title", "summary", "tlr_issue", "event_type")).lower()
    score = 0.0
    et = str(row.get("event_type") or "")
    if et in {"Litigation or sanction", "Legal AI failure", "Court or judicial use", "Professional guidance"}:
        score += 2.0
    if et in {"Other", "Industry development"}:
        score -= 1.5
    for kw in TLR_CALLOUT_KEYWORDS:
        if kw in text:
            score += 1.0
    if "deepfake" in text and not any(k in text for k in ("court", "legal", "filing", "deputy", "crime report")):
        score -= 0.5
    if any(h in text for h in TLR_WEAK_TITLE_HINTS):
        score -= 2.0
    return score


def _select_numbered_events(df: pd.DataFrame, max_n: int = MAX_NUMBERED) -> pd.DataFrame:
    """Top High-importance events ranked by TLR relevance (paper: up to 12 callouts)."""
    high = df[df["importance"].astype(str).str.strip().str.lower() == "high"].copy()
    if high.empty:
        pool = df.nlargest(max_n, "importance_score").copy()
    else:
        pool = high.copy()
        pool["tlr_callout_score"] = pool.apply(_tlr_callout_score, axis=1)
        pool = pool.sort_values(["tlr_callout_score", "date_parsed"], ascending=[False, True]).head(max_n)
    pool = pool.sort_values("date_parsed").copy()
    pool["callout_num"] = range(1, len(pool) + 1)
    return pool


def prepare_plot_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_parsed"] = _parse_date(out["date"])
    out = out.dropna(subset=["date_parsed"])
    out = out[(out["date_parsed"] >= pd.Timestamp(DATE_START)) & (out["date_parsed"] <= pd.Timestamp(DATE_END))].copy()
    out["importance_norm"] = (
        out["importance"].astype(str).str.strip().str.lower().map(IMPORTANCE_MAP).fillna(2).astype(int)
    )
    out["importance_score"] = out.apply(_importance_score, axis=1)
    out["bubble_size"] = out["importance_norm"].map(IMPORTANCE_SIZE)
    out = out.sort_values("date_parsed")
    out["y_pos"] = _spread_y_positions(out)
    return out


def _draw_chart_legends(ax: plt.Axes, df: pd.DataFrame) -> None:
    active_types = [et for et in EVENT_TYPES if et in set(df["event_type"].astype(str))]
    type_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=TYPE_COLORS[et],
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=7,
            label=et,
        )
        for et in active_types
    ]
    type_leg = ax.legend(
        handles=type_handles,
        title="Event type",
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        frameon=True,
        fontsize=6.5,
        title_fontsize=7.5,
        borderpad=0.45,
        labelspacing=0.3,
    )
    type_leg.get_frame().set_alpha(0.93)
    ax.add_artist(type_leg)

    size_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#888888",
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=np.sqrt(s) / 2.2,
            alpha=0.8,
            label=label,
        )
        for label, s in [("High", IMPORTANCE_SIZE[3]), ("Medium", IMPORTANCE_SIZE[2]), ("Low", IMPORTANCE_SIZE[1])]
    ]
    ax.legend(
        handles=size_handles,
        title="Importance",
        loc="upper right",
        bbox_to_anchor=(0.995, 0.58),
        frameon=True,
        fontsize=6.5,
        title_fontsize=7.5,
        borderpad=0.45,
    )


def _format_key_entries(numbered: pd.DataFrame, wrap_width: int = 92, entry_gap: str = "\n\n") -> str:
    blocks: list[str] = []
    for _, row in numbered.iterrows():
        n = int(row["callout_num"])
        title = str(row["title"]).strip()
        blocks.append(textwrap.fill(title, width=wrap_width, initial_indent=f"{n}. ", subsequent_indent="    "))
    return entry_gap.join(blocks)


def _draw_key_panel(ax_key: plt.Axes, numbered: pd.DataFrame) -> None:
    """Full-width key events block below chart (12 items, 6 per column)."""
    ax_key.set_xlim(0, 1)
    ax_key.set_ylim(0, 1)
    ax_key.axis("off")

    split = KEY_PANEL_COLUMNS
    left = _format_key_entries(numbered.iloc[:split], wrap_width=68, entry_gap="\n\n")
    right = (
        _format_key_entries(numbered.iloc[split:], wrap_width=68, entry_gap="\n\n")
        if split < len(numbered)
        else ""
    )

    text_kw = dict(
        fontsize=KEY_ENTRY_FONTSIZE,
        color="#222222",
        va="top",
        ha="left",
        linespacing=1.45,
        transform=ax_key.transAxes,
        clip_on=False,
    )
    ax_key.text(
        0.01,
        0.98,
        "Key events",
        fontsize=KEY_HEADING_FONTSIZE,
        fontweight="bold",
        va="top",
        ha="left",
        transform=ax_key.transAxes,
    )
    ax_key.text(0.01, 0.90, left, **text_kw)
    if right:
        ax_key.text(0.50, 0.90, right, **text_kw)


def plot_events_timeline(df: pd.DataFrame, output: Path | None = None) -> Path:
    plot_df = prepare_plot_df(df)
    if plot_df.empty:
        raise ValueError("No events in 2026 H1 window to plot.")

    numbered = _select_numbered_events(plot_df)
    out_path = Path(output or DEFAULT_OUTPUT)

    fig = plt.figure(figsize=(16, 15.5), dpi=150)
    fig.patch.set_facecolor("white")
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.95, 1.75], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax_key = fig.add_subplot(gs[1])
    ax.set_facecolor("#FAFAFA")

    for et in EVENT_TYPES:
        sub = plot_df[plot_df["event_type"] == et]
        if sub.empty:
            continue
        alpha = 0.78 if et not in {"Other", "Industry development"} else 0.42
        ax.scatter(
            sub["date_parsed"],
            sub["y_pos"],
            s=sub["bubble_size"],
            c=TYPE_COLORS.get(et, "#BAB0AC"),
            alpha=alpha,
            edgecolors="white",
            linewidths=0.8,
            zorder=2,
        )

    for _, row in numbered.iterrows():
        ax.annotate(
            str(int(row["callout_num"])),
            xy=(row["date_parsed"], row["y_pos"]),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
            path_effects=[pe.withStroke(linewidth=2.0, foreground="#222222")],
            zorder=6,
        )

    _draw_chart_legends(ax, plot_df)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", labelsize=CHART_TICK_FONTSIZE)
    ax.set_xlim(pd.Timestamp("2025-12-20"), pd.Timestamp(DATE_END))
    ax.set_ylim(0.05, 1.05)
    ax.set_yticks([])
    ax.grid(True, axis="x", linestyle="--", alpha=0.35, color="#CCCCCC")
    ax.grid(True, axis="y", linestyle=":", alpha=0.15, color="#DDDDDD")
    ax.set_xlabel("Date", fontsize=CHART_AXIS_LABEL_FONTSIZE)
    ax.set_title(
        f"Figure 1. Timeline of Trustworthy Legal Reasoning Developments, January–June 2026 (n={len(plot_df)})",
        fontsize=CHART_TITLE_FONTSIZE,
        fontweight="bold",
        pad=14,
    )
    _draw_key_panel(ax_key, numbered)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.05)
    plt.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    logger.info("Figure → %s", out_path)
    return out_path
