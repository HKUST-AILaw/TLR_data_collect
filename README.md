# TLR 2026 Data Collection

Semi-automated toolkit for the TLR 2026 mid-year dataset: **events**, **Legal AI products**, **publications**, and **policies** (2026-01-01 — 2026-06-30).

This repository includes the collection code plus **final CSV tables and PNG figures** in `data/final/`.

## Setup

```bash
cd TLR_data_collect
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
copy .env.example .env          # fill OPENALEX_EMAIL, API keys as needed
```

## Quick run (four datasets)

```bash
python -m tlr_collect init

# Publications (most automated)
python -m tlr_collect collect-publications
python -m tlr_collect enrich-publications --classify

# Events (copy AIID CSVs to data/raw/aiid/ — see https://incidentdatabase.ai/research/snapshots/)
python -m tlr_collect collect-events
python -m tlr_collect enrich-events

# Products
python -m tlr_collect collect-products
python -m tlr_collect discover-products
python -m tlr_collect enrich-products

# Policies (DPA_API_KEY in .env)
python -m tlr_collect collect-policies
python -m tlr_collect scrape-policies
python -m tlr_collect enrich-policies

python -m tlr_collect export
python -m tlr_collect figures
```

Or run collectors only: `python -m tlr_collect collect-all`

Smoke test (few rows, no LLM):

```bash
python -m tlr_collect collect-all --limit 5 --max-pages 1 --no-arxiv
python -m tlr_collect enrich-publications --classify --limit 5 --no-llm
python -m tlr_collect enrich-events --limit 5 --no-llm
python -m tlr_collect enrich-products --limit 5 --no-llm
python -m tlr_collect enrich-policies --limit 5 --no-llm
python -m tlr_collect export
python -m tlr_collect figures
```

## Outputs

| File | Description |
|------|-------------|
| `data/final/01_events.csv` | TLR-related incidents |
| `data/final/02_legal_ai_products.csv` | Legal AI products |
| `data/final/03_publications.csv` | Legal AI papers |
| `data/final/04_policies.csv` | Legal AI policies |
| `data/final/*.png` | Figure 1–4 (from `python -m tlr_collect figures`) |

Intermediate files go to `data/staging/` (gitignored). Raw downloads go to `data/raw/` (gitignored).

## API keys (optional per dataset)

| Key | Used for |
|-----|----------|
| `OPENALEX_EMAIL` | Publication recall (polite pool) |
| `OPENAI_API_KEY` | `enrich-*` LLM fields |
| `DPA_API_KEY` | Policy recall |
| `DPA_AUTH_TOKEN` | Full DPA descriptions / official URLs |
| `SERPAPI_API_KEY` | Product URL discovery |

## Project layout

```
TLR_data_collect/
├── tlr_collect/       # Python package + CLI
├── data/final/        # Final CSV tables + PNG figures
├── requirements.txt
└── .env.example
```

## License

MIT — see [LICENSE](LICENSE).
