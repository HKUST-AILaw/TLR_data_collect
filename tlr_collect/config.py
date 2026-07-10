from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATE_START = "2026-01-01"
DATE_END = "2026-06-30"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
STAGING_DIR = DATA_DIR / "staging"
FINAL_DIR = DATA_DIR / "final"
FIGURES_DIR = PROJECT_ROOT / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

# OpenAlex polite pool — set OPENALEX_EMAIL in .env
OPENALEX_EMAIL = os.getenv("OPENALEX_EMAIL", "")
OPENALEX_BASE = "https://api.openalex.org"

# Digital Policy Alert API (hosted on GTA infrastructure)
# Keys: https://digitalpolicyalert.org/account/api-keys
DPA_API_KEY = os.getenv("DPA_API_KEY", "")
DPA_API_BASE = os.getenv("DPA_API_BASE", "https://api.globaltradealert.org/api/v1")
# Browser login JWT for full event descriptions + official source URLs (Bearer auth).
# Copy from DevTools → Network → api.globaltradealert.org → Authorization header.
DPA_AUTH_TOKEN = os.getenv("DPA_AUTH_TOKEN", "")
DPA_AUTH_API_BASE = os.getenv("DPA_AUTH_API_BASE", "https://api.globaltradealert.org")
# Boolean keyword query for POST /dpa/events/ (| = OR, & = AND)
DPA_LEGAL_AI_QUERY = os.getenv(
    "DPA_LEGAL_AI_QUERY",
    '(AI | "artificial intelligence" | "generative AI" | algorithm) '
    '& (court | judiciary | lawyer | lawyers | attorney | litigation | '
    '"legal services" | "legal profession" | "legal AI" | "practice of law" | solicitor)',
)

# Optional: LLM for field extraction
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "180"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
# Product LLM payloads — temporarily lowered for 504 testing; restore 7000/7500 when stable
PRODUCT_LLM_SCREEN_TEXT_LIMIT = int(os.getenv("PRODUCT_LLM_SCREEN_TEXT_LIMIT", "7500"))
PRODUCT_LLM_ENRICH_TEXT_LIMIT = int(os.getenv("PRODUCT_LLM_ENRICH_TEXT_LIMIT", "7500"))

# SerpAPI — product URL discovery (https://serpapi.com/)
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "")
SERPAPI_RESULTS_PER_QUERY = int(os.getenv("SERPAPI_RESULTS_PER_QUERY", "20"))
HTTP_TIMEOUT_SECONDS = int(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))
DISCOVERY_MAX_LINKS_PER_SEED = int(os.getenv("DISCOVERY_MAX_LINKS_PER_SEED", "60"))

PRODUCT_DISCOVERY_SEEDS = tuple(
    seed.strip()
    for seed in os.getenv(
        "PRODUCT_DISCOVERY_SEEDS",
        "https://directory.lawnext.com/,"
        "https://techindex.law.stanford.edu/,"
        "https://hub.legaltechnologyhub.com/vendors",
    ).split(",")
    if seed.strip()
)

PRODUCT_SERP_QUERIES = tuple(
    query.strip()
    for query in os.getenv(
        "PRODUCT_SERP_QUERIES",
        '"legal AI" product launch 2026|'
        '"legal tech" "general availability" 2026|'
        '"legal AI" beta 2026|'
        '"legal AI platform" announcement 2026|'
        '"legal copilot" launch 2026|'
        'site:lawnext.com legal AI 2026|'
        'site:artificiallawyer.com legal AI launch 2026|'
        'site:legaltechnologyhub.com AI 2026|'
        'site:prnewswire.com "legal AI" 2026|'
        'site:businesswire.com legal AI 2026|'
        'CoCounsel "general availability" 2026|'
        'Harvey legal AI 2026|'
        'Lexis+ AI Protégé launch 2026',
    ).split("|")
    if query.strip()
)

# Legal AI keyword filter (events / policies recall)
# Multi-word phrases use substring match; single words use word boundaries in events.py
# to avoid matching "legal" inside "illegal".
LEGAL_KEYWORDS = (
    "legal ai",
    "legal research",
    "legal observer",
    "legal observers",
    "legal name",
    "legal quotation",
    "legal quotations",
    "legal error",
    "legal errors",
    "legal basis",
    "legal services",
    "legal writing",
    "legal tech",
    "case law",
    "law firm",
    "law firms",
    "bar association",
    "contract review",
    "class action",
    "labor-court",
    "labor court",
    "unlicensed law",
    "practice of law",
    "legal",
    "lawyer",
    "lawyers",
    "court",
    "courts",
    "judicial",
    "judiciary",
    "litigation",
    "attorney",
    "attorneys",
    "citation",
    "citations",
    "hallucinat",
    "compliance",
    "solicitor",
    "paralegal",
    "lawsuit",
    "subpoena",
    "appellate",
    "sanction",
    "sanctioned",
    "misappropriat",
    "expert review",
    "brief",
    "motion",
    "bankruptcy",
)

PUBLICATION_SEARCH_TERMS = (
    "trustworthy legal reasoning",
    "legal AI",
    "legal LLM",
    "legal RAG",
    "legal agent",
    "legal benchmark",
    "legal reasoning verification",
    "hallucinated citation legal",
    "statutory interpretation LLM",
    "case law analysis",
)

for d in (RAW_DIR, STAGING_DIR, FINAL_DIR, FIGURES_DIR, DOCS_DIR):
    d.mkdir(parents=True, exist_ok=True)
