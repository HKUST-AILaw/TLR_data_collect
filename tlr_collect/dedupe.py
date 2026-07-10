from __future__ import annotations

import re

import pandas as pd
from rapidfuzz import fuzz


def _norm_title(title: str) -> str:
    t = str(title or "").lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def dedupe_publications(df: pd.DataFrame, title_col: str = "title", doi_col: str = "doi_or_url") -> pd.DataFrame:
    """Keep formal version: DOI first, then highest publication_status rank."""
    if df.empty:
        return df

    status_rank = {
        "journal": 5,
        "conference": 4,
        "workshop": 3,
        "preprint": 2,
        "report": 1,
    }

    out = df.copy()
    out["_doi_key"] = out[doi_col].astype(str).str.extract(r"(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", flags=re.I)[0]
    out["_doi_key"] = out["_doi_key"].fillna("")
    out["_title_key"] = out[title_col].map(_norm_title)
    out["_status_rank"] = out.get("publication_status", pd.Series(dtype=str)).astype(str).str.lower().map(status_rank).fillna(0)

    def pick_group(g: pd.DataFrame) -> pd.Series:
        if len(g) == 1:
            return g.iloc[0]
        # Prefer row with DOI, then higher status, then earlier date if tie
        g2 = g.sort_values(["_status_rank", "publication_date"], ascending=[False, True])
        return g2.iloc[0]

    keys = []
    for _, row in out.iterrows():
        if row["_doi_key"]:
            keys.append(f"doi:{row['_doi_key'].lower()}")
        else:
            keys.append(f"title:{row['_title_key'][:80]}")
    out["_dedupe_key"] = keys

    kept = []
    for _, group in out.groupby("_dedupe_key", sort=False):
        kept.append(pick_group(group))
    deduped = pd.DataFrame(kept).reset_index(drop=True)
    return deduped.drop(columns=[c for c in deduped.columns if c.startswith("_")], errors="ignore")


def dedupe_by_columns(
    df: pd.DataFrame,
    key_cols: list[str],
    title_col: str | None = None,
    fuzzy_threshold: int = 92,
) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    seen: list[tuple[str, int]] = []
    keep_indices: list[int] = []

    for idx, row in out.iterrows():
        key_parts = [str(row.get(c, "") or "").strip().lower() for c in key_cols]
        key = "|".join(key_parts)
        if key.replace("|", "").strip():
            if key in [s[0] for s in seen]:
                continue
            seen.append((key, idx))
            keep_indices.append(idx)
            continue

        if title_col:
            title = _norm_title(row.get(title_col, ""))
            duplicate = False
            for _, prev_idx in seen:
                prev_title = _norm_title(out.at[prev_idx, title_col])
                if title and prev_title and fuzz.token_sort_ratio(title, prev_title) >= fuzzy_threshold:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen.append((title, idx))
        keep_indices.append(idx)

    return out.loc[keep_indices].reset_index(drop=True)
