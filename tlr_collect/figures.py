from __future__ import annotations

import logging
import random
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from tlr_collect.config import FINAL_DIR
from tlr_collect.figure1_events import plot_events_timeline
from tlr_collect.figure2_products import plot_products_map
from tlr_collect.figure4_policies import plot_policies_map
from tlr_collect.io_utils import FINAL_BASENAMES, read_table, write_table
from tlr_collect.taxonomy import LEGAL_TASKS, TECHNICAL_METHODS, TRUSTWORTHINESS_FOCUS

logger = logging.getLogger(__name__)

FIGURE3_SAMPLE_MIN = 35
FIGURE3_SAMPLE_MAX = 70

TASK_PALETTE = [
    "#4E79A7", "#59A14F", "#E15759", "#76B7B2", "#F28E2B", "#EDC948",
    "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC", "#86BCB6", "#D37295",
]
METHOD_PALETTE = [
    "#F58518", "#E45756", "#72B7B2", "#54A24B", "#EECA3B", "#B279A2",
    "#FF9DA7", "#9D755D", "#BAB0AC", "#4C78A8", "#F1CE63", "#A0CBE8",
]
FOCUS_PALETTE = [
    "#59A14F", "#4E79A7", "#E15759", "#76B7B2", "#F28E2B", "#B07AA1",
    "#FF9DA7", "#9C755F", "#EDC948", "#86BCB6", "#D37295", "#499894",
]

FIGURE3_TITLE = (
    "Figure 3. Research Flows across Legal Tasks, Technical Methods, "
    "and Trustworthiness Dimensions in 2026 Legal AI Research"
)

DEFAULT_FIGURE_PNG = {
    "events": FINAL_DIR / "01_events.png",
    "products": FINAL_DIR / "02_legal_ai_products.png",
    "publications": FINAL_DIR / "03_publications.png",
    "policies": FINAL_DIR / "04_policies.png",
}


def _save_plotly_figure(fig, png_path: Path, *, width: int, height: int) -> Path:
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.write_image(str(png_path), width=width, height=height, scale=2)
    except Exception as exc:
        logger.warning("PNG export failed for %s (%s). Install kaleido: pip install kaleido", png_path.name, exc)
        html_path = png_path.with_suffix(".html")
        fig.write_html(str(html_path))
        logger.info("Figure → %s (HTML fallback)", html_path)
        return html_path
    logger.info("Figure → %s", png_path)
    return png_path


def _load_final(name: str) -> pd.DataFrame:
    """Prefer CSV (export always writes both; CSV avoids stale xlsx)."""
    csv_path = FINAL_DIR / f"{FINAL_BASENAMES[name]}.csv"
    xlsx_path = FINAL_DIR / f"{FINAL_BASENAMES[name]}.xlsx"
    if csv_path.exists():
        return read_table(csv_path)
    if xlsx_path.exists():
        return read_table(xlsx_path)
    raise FileNotFoundError(f"Missing final table for {name!r}. Run: python -m tlr_collect export")


def _split_multivalue(val: str) -> list[str]:
    if not val or pd.isna(val):
        return []
    for sep in (";", "|", ","):
        if sep in str(val):
            return [x.strip() for x in str(val).split(sep) if x.strip()]
    return [str(val).strip()]


def sample_publications_df(
    df: pd.DataFrame,
    *,
    n: int | None = None,
    n_min: int = FIGURE3_SAMPLE_MIN,
    n_max: int = FIGURE3_SAMPLE_MAX,
    seed: int = 42,
) -> tuple[pd.DataFrame, int]:
    if df.empty:
        return df, 0
    if n is None:
        rng = random.Random(seed)
        n = rng.randint(n_min, n_max)
    k = min(max(n, 1), len(df))
    if k >= len(df):
        return df.copy(), len(df)
    sampled = df.sample(n=k, random_state=seed).sort_index()
    logger.info("Sampled %d / %d publications for Figure 3 (seed=%d)", k, len(df), seed)
    return sampled, k


def _ordered_nodes(values: set[str], preferred: list[str]) -> list[str]:
    ordered = [v for v in preferred if v in values]
    extras = sorted(values - set(ordered))
    return ordered + extras


def _palette_map(labels: list[str], palette: list[str]) -> dict[str, str]:
    return {label: palette[i % len(palette)] for i, label in enumerate(labels)}


def _hex_to_rgba(hex_color: str, alpha: float = 0.42) -> str:
    color = hex_color.lstrip("#")
    if len(color) != 6:
        return f"rgba(150,150,150,{alpha})"
    r, g, b = int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def figure1_timeline(output: Path | None = None) -> Path:
    return plot_events_timeline(_load_final("events"), output=output or DEFAULT_FIGURE_PNG["events"])


def figure2_product_heatmap(output: Path | None = None) -> Path:
    return plot_products_map(_load_final("products"), output=output or DEFAULT_FIGURE_PNG["products"])


def figure3_sankey(
    output: Path | None = None,
    *,
    publications: Path | pd.DataFrame | None = None,
    quality_ab_only: bool = True,
    sample_n: int | None = None,
    sample_target: bool = False,
    sample_seed: int = 42,
    save_sample: Path | None = None,
) -> Path:
    if isinstance(publications, pd.DataFrame):
        df = publications.copy()
    elif publications is not None:
        df = read_table(Path(publications))
    else:
        df = _load_final("publications")

    if quality_ab_only and "quality_level" in df.columns:
        df = df[df["quality_level"].astype(str).str.upper().isin(["A", "B"])]

    total_before = len(df)
    if sample_n is not None or sample_target:
        df, sample_k = sample_publications_df(df, n=sample_n, seed=sample_seed)
        if save_sample is not None:
            write_table(df, Path(save_sample))
            logger.info("Saved Figure 3 sample → %s", save_sample)
    else:
        sample_k = total_before

    tm_links: dict[tuple[str, str], int] = {}
    mf_links: dict[tuple[str, str], int] = {}
    task_nodes: set[str] = set()
    method_nodes: set[str] = set()
    focus_nodes: set[str] = set()

    for _, row in df.iterrows():
        tasks = _split_multivalue(row.get("legal_task", "")) or ["Other"]
        methods = _split_multivalue(row.get("technical_method", "")) or ["Other"]
        focuses = _split_multivalue(row.get("trustworthiness_focus", "")) or ["Other"]
        for t in tasks:
            task_nodes.add(t)
            for m in methods:
                method_nodes.add(m)
                tm_links[(t, m)] = tm_links.get((t, m), 0) + 1
                for f in focuses:
                    focus_nodes.add(f)
                    mf_links[(m, f)] = mf_links.get((m, f), 0) + 1

    labels: list[str] = []
    index: dict[str, int] = {}
    node_x: list[float] = []
    node_y: list[float] = []
    node_color: list[str] = []

    def _y_positions(n: int) -> list[float]:
        if n <= 1:
            return [0.5]
        return [i / (n - 1) for i in range(n)]

    def idx(label: str, prefix: str, x: float, y: float, color: str) -> int:
        key = f"{prefix}:{label}"
        if key not in index:
            index[key] = len(labels)
            labels.append(label)
            node_x.append(x)
            node_y.append(y)
            node_color.append(color)
        return index[key]

    task_order = _ordered_nodes(task_nodes, LEGAL_TASKS)
    method_order = _ordered_nodes(method_nodes, TECHNICAL_METHODS)
    focus_order = _ordered_nodes(focus_nodes, TRUSTWORTHINESS_FOCUS)
    task_colors = _palette_map(task_order, TASK_PALETTE)
    method_colors = _palette_map(method_order, METHOD_PALETTE)
    focus_colors = _palette_map(focus_order, FOCUS_PALETTE)

    for label, y in zip(task_order, _y_positions(len(task_order))):
        idx(label, "task", 0.01, y, task_colors[label])
    for label, y in zip(method_order, _y_positions(len(method_order))):
        idx(label, "method", 0.5, y, method_colors[label])
    for label, y in zip(focus_order, _y_positions(len(focus_order))):
        idx(label, "focus", 0.99, y, focus_colors[label])

    source, target, value, link_color = [], [], [], []
    for (task, method), cnt in tm_links.items():
        source.append(idx(task, "task", 0.01, 0.5, task_colors.get(task, "#888888")))
        target.append(idx(method, "method", 0.5, 0.5, method_colors.get(method, "#888888")))
        value.append(cnt)
        link_color.append(_hex_to_rgba(task_colors.get(task, "#888888")))
    for (method, focus), cnt in mf_links.items():
        source.append(idx(method, "method", 0.5, 0.5, method_colors.get(method, "#888888")))
        target.append(idx(focus, "focus", 0.99, 0.5, focus_colors.get(focus, "#888888")))
        value.append(cnt)
        link_color.append(_hex_to_rgba(method_colors.get(method, "#888888")))

    title = f"{FIGURE3_TITLE}<br><sup>n={sample_k} papers (2026 H1, quality A/B)</sup>"
    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=18,
                    line=dict(color="rgba(0,0,0,0.35)", width=0.5),
                    label=labels,
                    x=node_x,
                    y=node_y,
                    color=node_color,
                ),
                link=dict(source=source, target=target, value=value, color=link_color),
            )
        ]
    )
    fig.update_layout(title_text=title, height=780, font=dict(size=11))
    return _save_plotly_figure(fig, output or DEFAULT_FIGURE_PNG["publications"], width=1400, height=780)


def figure4_policies_map(output: Path | None = None) -> Path:
    return plot_policies_map(_load_final("policies"), output=output or DEFAULT_FIGURE_PNG["policies"])


def generate_all_figures(*, publications: Path | None = None) -> list[Path]:
    paths: list[Path] = []
    for name, fn in (
        ("figure1", figure1_timeline),
        ("figure2", figure2_product_heatmap),
        ("figure3", lambda: figure3_sankey(publications=publications)),
        ("figure4", figure4_policies_map),
    ):
        try:
            paths.append(fn())
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Skip %s: %s", name, exc)
    return paths
