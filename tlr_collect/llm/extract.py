from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from tlr_collect.config import (
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_SECONDS,
    OPENAI_API_BASE,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from tlr_collect.jurisdiction import jurisdiction_prompt_list
from tlr_collect.taxonomy import LEGAL_TASKS, TECHNICAL_METHODS, TRUSTWORTHINESS_FOCUS

logger = logging.getLogger(__name__)

_RETRYABLE_HTTP_STATUS = frozenset({429, 502, 503, 504})

SYSTEM_PROMPT = f"""You structure Legal AI research records for the TLR 2026 dataset.
Return strict JSON only with keys relevant to the record_type.

For publications task=enrich return only:
- key_result: <=40 words, the single most important empirical or evaluative finding (numbers/metrics if present)

For publications task=classify return only (use empty string when unknown):
- key_result: <=40 words (same as enrich)
- legal_task: semicolon-separated labels from: {", ".join(LEGAL_TASKS)}
- technical_method: semicolon-separated labels from: {", ".join(TECHNICAL_METHODS)}
- trustworthiness_focus: semicolon-separated labels from: {", ".join(TRUSTWORTHINESS_FOCUS)}
- models: named models or architectures (e.g. GPT-4, Llama-3, BERT); semicolon-separated if multiple
- dataset: benchmark or corpus names used; semicolon-separated if multiple
- jurisdiction: legal system or country/region studied (free text, e.g. United States, EU, India)
- languages: language(s) of legal text or study (e.g. en, zh, multilingual)
- evaluation_method: metrics or evaluation protocol (e.g. accuracy, F1, human eval, win rate)
- contribution: <=150 words, concise summary of the paper's main contribution for Legal AI researchers

Pick the closest allowed labels for legal_task, technical_method, trustworthiness_focus; use Other only when nothing fits.
Do not invent datasets, models, or metrics not supported by the text.

For events include:
- country: ISO 3166-1 alpha-2 code, or EU, GLOBAL, UNKNOWN (see list below)
- jurisdiction: sub-national legal scope as free text (state/province/city/court circuit), NOT the country code
- event_type: one of Product launch, Institutional deployment, Court or judicial use, Legal AI failure, Litigation or sanction, Professional guidance, Benchmark or dataset, Industry development, Other
- actor_type: Court / judiciary, Law firm / legal professional, Technology vendor, Government agency, Other
- tlr_issue: concise trustworthiness issue tags for legal AI
- importance: High, Medium, or Low (TLR relevance, not general AI harm severity)
- verification_status: partially verified only when unsure; never output verified
- summary: omit unless explicitly asked to rewrite

For policies enrichment include:
- binding: yes, no, or partial
- legal_ai_scope: Legal AI use cases regulated or addressed (<=30 words)
- tlr_focus: trustworthy legal reasoning issues (tags, <=30 words)
- summary: 100-150 word English abstract of the policy for Legal AI researchers
- main_requirements: bullet-style key obligations (<=120 words)
- issuing_body: specific agency or court if inferable from title (not just country name)

For policies screening (task=screen) return only:
- include_in_tlr: yes or no
- confidence: high, medium, or low
- reason: <=40 words

For policies date review (task=dates) return only:
- publication_date: YYYY-MM-DD (propose/adopt/sign/file/rule date for TLR)
- effective_date: YYYY-MM-DD or empty (entry into force only; empty for court rulings without separate effective date)
- policy_status: proposed / adopted / published / in force / enforcement / under deliberation / under investigation / under appeal (best match from timeline)

When a DPA intervention timeline is provided, use it to validate dates and status. Prefer timeline action_type over catalog metadata.

For products enrichment include:
- product_name: canonical product name
- company: vendor or publisher
- launch_date: YYYY-MM-DD for first public launch, GA, major update, or first deployment in 2026H1 only; empty if not evidenced
- release_type: one of New launch, GA, Major update, First deployment, Other
- headquarters_country: ISO 3166-1 alpha-2 code, or EU, GLOBAL, UNKNOWN (see list below)
- headquarters_city: city if known
- deployment_country: where first deployed if different from HQ (ISO code or empty)
- target_jurisdiction: legal markets served (free text)
- product_type: one of Legal research, Legal question answering, Legal drafting, Contract review, Litigation support, Compliance, Judicial or court AI, Public legal service, General legal copilot, Other
- legal_tasks: comma-separated legal functions
- technical_method: e.g. RAG, fine-tuned LLM, agent workflow
- underlying_model: named model if disclosed (GPT-4, Claude, etc.)
- official_url: vendor product or release-notes page (must appear in source text; do not guess domains)
- source_url: independent article or directory page URL used as secondary evidence
- summary: 80-120 word English description for researchers
- verification_status: partially verified only when launch_date and at least one URL are supported by text; never output verified

For products screening (task=screen) return only:
- include_in_tlr: yes or no
- confidence: high, medium, or low
- reason: <=40 words
- launch_date: YYYY-MM-DD if clearly stated in source, else empty

For products evidence interpretation (task=evidence) return only:
- include_in_tlr: yes / no / unsure
- confidence: high / medium / low
- is_legal_ai_product: yes / no / unsure
- confirmed_date: YYYY-MM-DD if directly evidenced, else empty
- release_type: new launch / beta / general release / major update / first deployment / other / empty
- llm_label: verified / partially verified / review / reject
- evidence_quote: exact short quote from provided text supporting the date and release/update, else empty
- nonproduct_reason: planning / funding / partnership / integration / directory / generic_ai / out_of_range / insufficient_evidence / empty
- reason: <=50 words explaining the evidence, not speculation

Use llm_label=verified only when the provided text includes both (1) a specific official product/release source or product page and (2) an independent source or source text confirming the date/release. Use partially verified when there is one strong source but not both. Use review when evidence is ambiguous. Use reject for planning, funding-only, directory/list-only, generic AI, or out-of-range records.

Exclude generic AI assistants without explicit legal function. Exclude items outside 2026-01-01..2026-06-30 unless the page clearly announces a launch/GA/update in that window.

Country/region codes:
{jurisdiction_prompt_list()}

Use empty string for unknown fields. Do not invent URLs. Never set verification_status to verified."""


def extract_fields_sync(
    record_type: str,
    text: str,
    title: str = "",
    *,
    task: str = "enrich",
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Call OneAPI chat/completions with sync httpx (same pattern as pillar1-app CLI)."""
    if not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set — LLM extraction skipped")
        return {}

    user_payload: dict[str, Any] = {
        "record_type": record_type,
        "task": task,
        "title": title,
        "text": text[:8000],
    }
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.1,
    }
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    base_url = OPENAI_API_BASE.rstrip("/")

    def _post(http: httpx.Client) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(LLM_MAX_RETRIES):
            try:
                resp = http.post(f"{base_url}/chat/completions", json=payload, headers=headers)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                return json.loads(content)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in _RETRYABLE_HTTP_STATUS:
                    raise
                last_exc = exc
            except httpx.TransportError as exc:
                last_exc = exc

            if attempt < LLM_MAX_RETRIES - 1:
                wait = 2**attempt
                logger.debug(
                    "LLM request failed (attempt %d/%d): %s; retrying in %ds",
                    attempt + 1,
                    LLM_MAX_RETRIES,
                    last_exc,
                    wait,
                )
                time.sleep(wait)
        if last_exc is not None:
            raise last_exc
        return {}

    if client is not None:
        return _post(client)

    with httpx.Client(timeout=LLM_TIMEOUT_SECONDS) as owned:
        return _post(owned)
