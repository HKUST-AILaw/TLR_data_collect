"""Map screening labels to paper-controlled vocabulary (TLR data spec)."""

from __future__ import annotations

# --- Paper-controlled vocabularies (TLR数据需求文档) ---

LEGAL_TASKS = [
    "Legal benchmark",
    "Legal research",
    "Retrieval and citation",
    "Legal question answering",
    "Statutory interpretation",
    "Case-law analysis",
    "Legal drafting",
    "Contract analysis",
    "Litigation support",
    "Compliance",
    "Court simulation",
    "Legal agent",
    "Public legal service",
    "Other",
]

TECHNICAL_METHODS = [
    "Benchmark or dataset",
    "RAG",
    "Agentic RAG",
    "Single agent",
    "Multi-agent",
    "Fine-tuning",
    "Post-hoc alignment",
    "Knowledge graph",
    "Formal or rule-based verification",
    "LLM-as-a-judge",
    "Human evaluation",
    "Simulation",
    "Other",
]

TRUSTWORTHINESS_FOCUS = [
    "Factual accuracy",
    "Citation correctness",
    "Authority validity",
    "Temporal validity",
    "Jurisdictional validity",
    "Traceability",
    "Uncertainty",
    "Human oversight",
    "Contestability",
    "Accountability",
    "Privacy",
    "Fairness",
    "Other",
]

# Screening (papers_screened / Codex) → paper labels (many-to-many)

LEGAL_TASK_MAP: dict[str, list[str]] = {
    "legal benchmark and evaluation": ["Legal benchmark"],
    "legal retrieval or rag": ["Legal research", "Retrieval and citation"],
    "legal consultation or qa": ["Legal question answering"],
    "legal reasoning or judgment analysis": ["Case-law analysis", "Statutory interpretation"],
    "legal drafting or writing": ["Legal drafting"],
    "contract analysis": ["Contract analysis"],
    "legal agents or simulation": ["Legal agent", "Court simulation"],
    "governance or professional responsibility": ["Compliance"],
    "legal ai system or method": ["Other"],
}

TECHNICAL_METHOD_MAP: dict[str, list[str]] = {
    "benchmarks_and_evaluation": ["Benchmark or dataset"],
    "legal_rag": ["RAG"],
    "authority_aware_retrieval": ["RAG", "Knowledge graph"],
    "legal_foundation_model_adaptation": ["Fine-tuning"],
    "legal_reasoning_methods": ["Knowledge graph", "Formal or rule-based verification"],
    "reasoning_verification": ["Formal or rule-based verification"],
    "hallucination_and_factuality": ["Post-hoc alignment"],
    "uncertainty_and_calibration": ["Post-hoc alignment"],
    "legal_agents_and_simulation": ["Multi-agent", "Simulation"],
    "human_ai_collaboration": ["Human evaluation"],
    "explainability_and_traceability": ["Formal or rule-based verification"],
    "contestability_and_accountability": ["Human evaluation"],
    "multilingual_and_cross_jurisdictional": ["Other"],
    "privacy_security_and_synthetic_data": ["Other"],
}

TRUSTWORTHINESS_MAP: dict[str, list[str]] = {
    "factual_accuracy": ["Factual accuracy"],
    "citation_or_evidence_grounding": ["Citation correctness"],
    "retrieval_quality": ["Citation correctness"],
    "authority_hierarchy": ["Authority validity"],
    "temporal_validity": ["Temporal validity"],
    "jurisdictional_validity": ["Jurisdictional validity"],
    "process_traceability": ["Traceability"],
    "uncertainty_or_refusal": ["Uncertainty"],
    "human_oversight_or_human_baseline": ["Human oversight"],
    "contestability_or_appeal": ["Contestability"],
    "institutional_accountability": ["Accountability"],
    "privacy_security_and_synthetic_data": ["Privacy"],
}

CONFIRMED_INCLUSION = {
    "seed_confirmed_include",
    "confirmed_include",
}

PROVISIONAL_INCLUSION = {
    "provisional_include_needs_human_confirmation",
    "needs_human_review_boundary_case",
}


def _norm_key(value: str) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def _split_values(raw: str) -> list[str]:
    if not raw or str(raw).strip() == "":
        return []
    text = str(raw)
    for sep in (";", "|", ","):
        if sep in text:
            return [x.strip() for x in text.split(sep) if x.strip()]
    return [text.strip()]


def _normalized_mapping(mapping: dict[str, list[str]]) -> dict[str, list[str]]:
    return {_norm_key(k): v for k, v in mapping.items()}


def map_multivalue(raw: str, mapping: dict[str, list[str]], allowed: list[str]) -> tuple[str, list[str]]:
    """Return (semicolon-joined labels, unmapped source tokens)."""
    mapped: list[str] = []
    unmapped: list[str] = []
    norm_map = _normalized_mapping(mapping)

    for token in _split_values(raw):
        key = _norm_key(token)
        if key in norm_map:
            for label in norm_map[key]:
                if label not in mapped:
                    mapped.append(label)
            continue
        # Already paper vocabulary?
        direct = next((a for a in allowed if _norm_key(a) == key), None)
        if direct:
            if direct not in mapped:
                mapped.append(direct)
            continue
        unmapped.append(token)

    return "; ".join(mapped), unmapped


def map_legal_task(raw: str) -> tuple[str, list[str]]:
    return map_multivalue(raw, LEGAL_TASK_MAP, LEGAL_TASKS)


def map_technical_method(raw: str) -> tuple[str, list[str]]:
    return map_multivalue(raw, TECHNICAL_METHOD_MAP, TECHNICAL_METHODS)


def map_trustworthiness_focus(raw: str) -> tuple[str, list[str]]:
    return map_multivalue(raw, TRUSTWORTHINESS_MAP, TRUSTWORTHINESS_FOCUS)
