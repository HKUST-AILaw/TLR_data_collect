from __future__ import annotations

import csv
import json
import logging
import re
import tarfile
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from tlr_collect.config import DATE_END, DATE_START, LEGAL_KEYWORDS, RAW_DIR
from tlr_collect.countries import normalize_country
from tlr_collect.io_utils import apply_row_limit, ensure_columns, staging_path, write_table

logger = logging.getLogger(__name__)

AIID_SNAPSHOT_INDEX = "https://incidentdatabase.ai/research/snapshots/"

_OFFICIAL_DOMAIN_HINTS = (
    ".gov",
    ".jus.br",
    "court",
    "judiciary",
    "supremecourt",
    "uscourts",
)
_MEDIA_DOMAIN_HINTS = (
    "reuters.com",
    "bloomberg",
    "abajournal.com",
    "law.com",
    "theguardian.com",
    "nytimes.com",
    "wired.com",
    "washingtonpost.com",
)
_LAW_FILING_DOMAIN_HINTS = (
    "prf-law.com",
    "lawfirm",
    "-law.com",
)


def _matches_legal(text: str) -> bool:
    low = (text or "").lower()
    for kw in LEGAL_KEYWORDS:
        if " " in kw or "-" in kw:
            if kw in low:
                return True
        elif re.search(rf"\b{re.escape(kw)}\b", low):
            return True
    return False


def _in_range(date_str: str) -> bool:
    if not date_str:
        return False
    d = date_str[:10]
    return DATE_START <= d <= DATE_END


def _parse_entity_list(raw: str) -> list[str]:
    if not raw or raw.strip() in {"", "[]"}:
        return []
    try:
        parsed = json.loads(raw.replace('""', '"'))
        if isinstance(parsed, list):
            return [str(x).replace("-", " ").strip() for x in parsed if str(x).strip()]
    except json.JSONDecodeError:
        pass
    return [part.strip().strip('"') for part in re.findall(r'"([^"]+)"', raw)]


def _parse_report_ids(raw: str) -> list[str]:
    return re.findall(r"\d+", raw or "")


def _report_date(report: dict[str, str]) -> str:
    for key in ("date_published", "date_submitted", "date_modified"):
        val = report.get(key) or ""
        if val:
            return val[:10]
    return ""


def _find_aiid_snapshot_dir(incidents_path: Path | None = None) -> Path | None:
    """Return data/raw/aiid only when both incidents.csv and reports.csv are present."""
    aiid_dir = RAW_DIR / "aiid"
    candidates: list[Path] = []
    if incidents_path and incidents_path.parent.resolve() == aiid_dir.resolve():
        candidates.append(incidents_path.parent)
    if aiid_dir.exists():
        candidates.append(aiid_dir)
    for directory in candidates:
        if (directory / "incidents.csv").exists() and (directory / "reports.csv").exists():
            return directory
    return None


def _load_reports_index(reports_path: Path) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    with reports_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            report_number = str(row.get("report_number") or row.get("ref_number") or "").strip()
            if report_number:
                index[report_number] = row
    return index


def _load_classification_table(path: Path, incident_col: str = "Incident ID") -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    table: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            incident_id = str(row.get(incident_col) or row.get("Incident Number") or "").strip()
            if incident_id:
                table[incident_id] = row
    return table


def _pick_reports(
    report_ids: list[str], reports_index: dict[str, dict[str, str]]
) -> list[dict[str, str]]:
    reports = [reports_index[rid] for rid in report_ids if rid in reports_index]
    return sorted(reports, key=lambda item: _report_date(item) or "9999-99-99")


def _score_official_url(url: str, domain: str) -> int:
    low_url = (url or "").lower()
    low_domain = (domain or "").lower()
    score = 0
    if any(hint in low_url or hint in low_domain for hint in _OFFICIAL_DOMAIN_HINTS):
        score += 100
    if any(hint in low_domain for hint in _LAW_FILING_DOMAIN_HINTS):
        score += 80
    if any(hint in low_domain for hint in _MEDIA_DOMAIN_HINTS):
        score += 40
    if "reuters.com" in low_domain or "abajournal.com" in low_domain:
        score += 10
    return score


def _choose_sources(
    reports: list[dict[str, str]], incident_id: str
) -> tuple[str, str, str]:
    if not reports:
        aiid_url = f"https://incidentdatabase.ai/cite/{incident_id}"
        return "", aiid_url, ""

    ranked = sorted(
        reports,
        key=lambda item: (
            -_score_official_url(item.get("url", ""), item.get("source_domain", "")),
            _report_date(item) or "9999-99-99",
        ),
    )
    official = ranked[0].get("url", "")
    official_date = _report_date(ranked[0])

    secondary_candidates = [item for item in ranked[1:] if item.get("url")]
    if secondary_candidates:
        secondary = secondary_candidates[0].get("url", "")
    else:
        secondary = f"https://incidentdatabase.ai/cite/{incident_id}"

    return official, secondary, official_date


def _infer_event_type(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("sanction", "sanctioned", "fined", "citation", "hallucinat", "fabricated", "phantom")):
        return "Litigation or sanction"
    if any(k in low for k in ("class action", "lawsuit", "litigation", "appeals court", "district judge")):
        return "Litigation or sanction"
    if any(k in low for k in ("court", "judicial", "judiciary", "labor-court", "labor court")):
        return "Court or judicial use"
    if any(k in low for k in ("policy", "regulation", "guidance")):
        return "Professional guidance"
    if any(k in low for k in ("launch", "release", "product", "feature")):
        return "Industry development"
    return "Legal AI failure"


def _infer_actor_type(text: str, actors: list[str]) -> str:
    low = text.lower()
    actor_text = " ".join(actors).lower()
    if any(
        k in actor_text
        for k in (
            "grammarly",
            "openai",
            "anthropic",
            "google",
            "microsoft",
            "superhuman",
            "xai",
            "meta",
        )
    ):
        return "Technology vendor"
    if any(k in low for k in ("law firm", "attorney", "lawyer", "prosecutor", "counsel")):
        return "Law firm / legal professional"
    if any(k in low for k in ("department of", "doj", "dhs", "government", "agency")):
        return "Government agency"
    if re.search(r"\b(court|judge|circuit|judiciary)\b", low):
        return "Court / judiciary"
    return "Other"


def _infer_tlr_issue(text: str) -> str:
    low = text.lower()
    issues: list[str] = []
    if any(k in low for k in ("hallucinat", "fabricated", "phantom", "fake citation", "fictitious reference")):
        issues.append("hallucinated citation / false authority")
    if any(k in low for k in ("misappropriat", "without consent", "expert review")):
        issues.append("misattribution / unauthorized expert impersonation")
    if any(k in low for k in ("sanction", "sanctioned")):
        issues.append("professional responsibility / court sanction")
    if any(k in low for k in ("unlicensed", "practice of law")):
        issues.append("unauthorized practice of law")
    if any(k in low for k in ("prompt injection", "manipulate")):
        issues.append("adversarial manipulation of legal AI")
    return "; ".join(issues)


def _location_from_cset(cset_row: dict[str, str]) -> tuple[str, str]:
    country_raw = cset_row.get("Location Country (two letters)", "") or ""
    country = normalize_country(country_raw) or normalize_country(
        cset_row.get("Location Region", "")
    )
    city = (cset_row.get("Location City", "") or "").strip()
    state = (cset_row.get("Location State/Province (two letters)", "") or "").strip()
    subnational = ", ".join(part for part in (city, state) if part)
    return country, subnational


def _harmed_party_hints(raw: str) -> str:
    parties = _parse_entity_list(raw)
    hints: list[str] = []
    for party in parties:
        low = party.lower()
        if "epistemic-integrity" in low:
            hints.append("epistemic integrity")
        if "legal-observer" in low or "legal observer" in low:
            hints.append("legal observer harm")
    return "; ".join(dict.fromkeys(hints))


def _mit_hints(mit_row: dict[str, str]) -> str:
    if not mit_row:
        return ""
    domain = (mit_row.get("Risk Domain") or "").strip()
    subdomain = (mit_row.get("Risk Subdomain") or "").strip()
    if domain and subdomain:
        return f"{domain} / {subdomain}"
    return domain or subdomain


def _build_search_text(
    incident: dict[str, str],
    reports: list[dict[str, str]],
    cset_row: dict[str, str],
    mit_row: dict[str, str],
) -> str:
    chunks = [str(v) for v in incident.values()]
    chunks.extend(
        value
        for report in reports
        for value in (
            report.get("title", ""),
            report.get("description", ""),
            report.get("text", ""),
            report.get("tags", ""),
        )
    )
    chunks.extend(str(v) for v in cset_row.values())
    chunks.extend(
        str(v)
        for key, v in mit_row.items()
        if key in {"Risk Domain", "Risk Subdomain", "Entity", "Intent"}
    )
    return " ".join(chunks)


def _map_aiid_incident(
    incident: dict[str, str],
    reports_index: dict[str, dict[str, str]],
    cset_rows: dict[str, dict[str, str]],
    mit_rows: dict[str, dict[str, str]],
) -> dict[str, Any] | None:
    incident_id = str(incident.get("incident_id") or "").strip()
    title = incident.get("title") or incident.get("Title") or ""
    desc = incident.get("description") or incident.get("Description") or ""
    date = (incident.get("date") or incident.get("Date") or "")[:10]

    report_ids = _parse_report_ids(incident.get("reports", ""))
    reports = _pick_reports(report_ids, reports_index)
    cset_row = cset_rows.get(incident_id, {})
    mit_row = mit_rows.get(incident_id, {})

    search_text = _build_search_text(incident, reports, cset_row, mit_row)
    if not _matches_legal(search_text):
        return None
    if not _in_range(date):
        return None

    deployers = _parse_entity_list(incident.get("Alleged deployer of AI system", ""))
    developers = _parse_entity_list(incident.get("Alleged developer of AI system", ""))
    actors = deployers or developers
    actor = "; ".join(name.title() for name in actors[:3])

    country, subnational = _location_from_cset(cset_row)
    if not country and reports:
        for report in reports:
            domain = (report.get("source_domain") or "").lower()
            if domain.endswith(".co.uk") or domain.endswith(".uk"):
                country = "GB"
                break
            if domain.endswith(".jus.br"):
                country = "BR"
                break
            body = (report.get("text", "") + " " + report.get("title", "")).lower()
            if domain.endswith(".com") and any(
                token in body for token in (" united states ", " u.s. ", " american ")
            ):
                country = "US"
                break

    official_source, secondary_source, source_date = _choose_sources(reports, incident_id)
    if not source_date:
        source_date = date

    full_text = f"{title} {desc} {search_text}"
    product_name = ""
    if deployers:
        product_name = deployers[0].replace("-", " ").title()

    tlr_issue = _infer_tlr_issue(full_text)
    extra_hints = " | ".join(
        part for part in (_harmed_party_hints(incident.get("Alleged harmed or nearly harmed parties", "")), _mit_hints(mit_row)) if part
    )
    if extra_hints and tlr_issue:
        tlr_issue = f"{tlr_issue}; AIID: {extra_hints}"
    elif extra_hints:
        tlr_issue = f"AIID: {extra_hints}"

    return {
        "date": date,
        "title": title or "",
        "original_title": title,
        "country": country,
        "jurisdiction": subnational,
        "actor": actor,
        "actor_type": _infer_actor_type(full_text, actors),
        "event_type": _infer_event_type(full_text),
        "product_name": product_name,
        "summary": desc or "",
        "tlr_issue": tlr_issue,
        "importance": "",
        "official_source": official_source,
        "secondary_source": secondary_source,
        "source_date": source_date,
        "verification_status": "partially verified" if len(reports) >= 2 else "",
    }


def get_aiid_snapshot_bundle(incidents_path: Path | None = None) -> dict[str, Any] | None:
    """Load incidents/reports/classifications for enrichment passes."""
    src = incidents_path or find_local_aiid_export()
    if src is None:
        return None
    snapshot_dir = _find_aiid_snapshot_dir(Path(src))
    if snapshot_dir is None:
        return None

    incidents_by_title: dict[str, dict[str, str]] = {}
    incidents_file = Path(src) if Path(src).name == "incidents.csv" else snapshot_dir / "incidents.csv"
    with incidents_file.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            title = row.get("title") or ""
            if title:
                incidents_by_title[title] = row

    return {
        "snapshot_dir": snapshot_dir,
        "incidents_by_title": incidents_by_title,
        "reports_index": _load_reports_index(snapshot_dir / "reports.csv"),
        "cset_rows": _load_classification_table(snapshot_dir / "classifications_CSETv1.csv"),
        "mit_rows": _load_classification_table(snapshot_dir / "classifications_MIT.csv"),
    }


def build_aiid_context(original_title: str, bundle: dict[str, Any]) -> dict[str, Any]:
    incident = bundle["incidents_by_title"].get(original_title, {})
    incident_id = str(incident.get("incident_id") or "")
    report_ids = _parse_report_ids(incident.get("reports", ""))
    reports = _pick_reports(report_ids, bundle["reports_index"])
    cset_row = bundle["cset_rows"].get(incident_id, {})
    mit_row = bundle["mit_rows"].get(incident_id, {})

    report_text = "\n\n".join(
        part
        for report in reports
        for part in (
            report.get("title", ""),
            report.get("description", ""),
            (report.get("text") or "")[:6000],
        )
        if part
    )

    country, subnational = _location_from_cset(cset_row)
    return {
        "incident_id": incident_id,
        "incident": incident,
        "reports": reports,
        "cset_row": cset_row,
        "mit_row": mit_row,
        "report_text": report_text,
        "country_hint": country,
        "jurisdiction_hint": subnational,
        "mit_hints": _mit_hints(mit_row),
        "harmed_hints": _harmed_party_hints(
            incident.get("Alleged harmed or nearly harmed parties", "")
        ),
    }


def load_aiid_snapshot(snapshot_dir: Path, incidents_path: Path | None = None) -> pd.DataFrame:
    snapshot_dir = Path(snapshot_dir)
    incidents_file = incidents_path or (snapshot_dir / "incidents.csv")
    reports_file = snapshot_dir / "reports.csv"
    if not incidents_file.exists():
        raise FileNotFoundError(incidents_file)

    reports_index = _load_reports_index(reports_file) if reports_file.exists() else {}
    cset_rows = _load_classification_table(snapshot_dir / "classifications_CSETv1.csv")
    mit_rows = _load_classification_table(snapshot_dir / "classifications_MIT.csv")

    rows: list[dict[str, Any]] = []
    with incidents_file.open(encoding="utf-8-sig", newline="") as handle:
        for incident in csv.DictReader(handle):
            mapped = _map_aiid_incident(incident, reports_index, cset_rows, mit_rows)
            if mapped:
                rows.append(mapped)

    logger.info(
        "AIID snapshot %s: %d candidates (reports=%d, cset=%d, mit=%d)",
        snapshot_dir,
        len(rows),
        len(reports_index),
        len(cset_rows),
        len(mit_rows),
    )
    return pd.DataFrame(rows)


def load_aiid_json(path: Path) -> pd.DataFrame:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    incidents = data if isinstance(data, list) else data.get("incidents", [])
    rows = []
    for inc in incidents:
        text = json.dumps(inc, ensure_ascii=False)
        if not _matches_legal(text):
            continue
        date = (inc.get("date", "") or "")[:10]
        if not _in_range(date):
            continue
        rows.append(
            {
                "date": date,
                "title": inc.get("title", "") or "",
                "original_title": inc.get("title", ""),
                "country": normalize_country(inc.get("country", "")),
                "jurisdiction": inc.get("location", ""),
                "actor": "",
                "actor_type": "",
                "event_type": "Other",
                "product_name": "",
                "summary": inc.get("description", "") or "",
                "tlr_issue": "",
                "importance": "",
                "official_source": inc.get("url", ""),
                "secondary_source": f"https://incidentdatabase.ai/cite/{inc.get('incident_id', '')}",
                "source_date": date,
                "verification_status": "partially verified",
            }
        )
    return pd.DataFrame(rows)


def find_local_aiid_export() -> Path | None:
    aiid_dir = RAW_DIR / "aiid"
    if not aiid_dir.exists():
        return None
    for pattern in ("incidents.csv", "*.csv", "*.json"):
        files = sorted(aiid_dir.glob(pattern), key=lambda item: item.stat().st_mtime, reverse=True)
        if files:
            return files[0]
    return None


_AIID_SNAPSHOT_CSV_NAMES = (
    "incidents.csv",
    "reports.csv",
    "classifications_CSETv1.csv",
    "classifications_MIT.csv",
)


def _extract_aiid_snapshot_csvs(archive: tarfile.TarFile, dest_dir: Path) -> Path | None:
    """Extract known AIID CSVs from a snapshot archive into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    incidents_path: Path | None = None
    for member in archive.getmembers():
        basename = Path(member.name).name
        if basename not in _AIID_SNAPSHOT_CSV_NAMES:
            continue
        extracted = archive.extractfile(member)
        if not extracted:
            continue
        out_path = dest_dir / basename
        out_path.write_bytes(extracted.read())
        if basename == "incidents.csv":
            incidents_path = out_path
    return incidents_path


def download_latest_aiid_csv() -> Path | None:
    api = "https://api.github.com/repos/responsible-ai-collaborative/aiid/releases?per_page=5"
    try:
        resp = requests.get(api, timeout=30, headers={"Accept": "application/vnd.github+json"})
        resp.raise_for_status()
        releases = resp.json()
    except requests.RequestException as exc:
        logger.warning("Could not list AIID releases: %s", exc)
        return None

    dest_dir = RAW_DIR / "aiid"
    dest_dir.mkdir(parents=True, exist_ok=True)

    for release in releases:
        for asset in release.get("assets", []):
            name = asset.get("name", "")
            if not name.endswith(".tar.bz2"):
                continue
            url = asset.get("browser_download_url")
            if not url:
                continue
            logger.info("Downloading AIID snapshot %s …", name)
            try:
                response = requests.get(url, timeout=120, stream=True)
                response.raise_for_status()
                content = response.content
            except requests.RequestException as exc:
                logger.warning("Download failed: %s", exc)
                continue

            with tarfile.open(fileobj=BytesIO(content), mode="r:bz2") as archive:
                incidents_path = _extract_aiid_snapshot_csvs(archive, dest_dir)
                if incidents_path is not None:
                    return incidents_path
    return None


def collect_events(source: Path | None = None, *, limit: int | None = None) -> pd.DataFrame:
    src = Path(source) if source else find_local_aiid_export()
    if src is None:
        src = download_latest_aiid_csv()

    if src is None or not Path(src).exists():
        logger.warning(
            "No AIID data found. Place incidents.csv (and reports.csv) in data/raw/aiid/ "
            "from https://incidentdatabase.ai/research/snapshots/"
        )
        df = ensure_columns(pd.DataFrame(), "events")
        write_table(df, staging_path("events"))
        return df

    src = Path(src)
    snapshot_dir = _find_aiid_snapshot_dir(src)

    if src.suffix.lower() == ".json":
        df = load_aiid_json(src)
    elif snapshot_dir is not None:
        df = load_aiid_snapshot(snapshot_dir, incidents_path=src)
    else:
        logger.warning("reports.csv not found near %s; URL enrichment disabled", src)
        df = load_aiid_snapshot(src.parent, incidents_path=src)

    df = ensure_columns(df, "events")
    df = apply_row_limit(df, limit, label="events")
    write_table(df, staging_path("events"))
    logger.info("Wrote %d event candidates from %s", len(df), src)
    return df
