from __future__ import annotations

EVENTS_COLUMNS = [
    "event_id",
    "date",
    "title",
    "original_title",
    "country",
    "jurisdiction",
    "actor",
    "actor_type",
    "event_type",
    "product_name",
    "summary",
    "tlr_issue",
    "importance",
    "official_source",
    "secondary_source",
    "source_date",
    "verification_status",
]

PRODUCTS_COLUMNS = [
    "product_id",
    "product_name",
    "company",
    "launch_date",
    "release_type",
    "headquarters_country",
    "headquarters_city",
    "deployment_country",
    "target_jurisdiction",
    "product_type",
    "legal_tasks",
    "technical_method",
    "underlying_model",
    "official_url",
    "source_url",
    "summary",
    "verification_status",
]

PUBLICATIONS_COLUMNS = [
    "paper_id",
    "title",
    "authors",
    "publication_date",
    "publication_status",
    "venue",
    "platform",
    "doi_or_url",
    "quality_level",
    "affiliation_country",
    "legal_task",
    "technical_method",
    "models",
    "dataset",
    "jurisdiction",
    "languages",
    "evaluation_method",
    "trustworthiness_focus",
    "contribution",
    "key_result",
    "code_available",
    "data_available",
    "verification_status",
]

POLICIES_COLUMNS = [
    "policy_id",
    "title",
    "original_title",
    "country_or_region",
    "issuing_body",
    "publication_date",
    "effective_date",
    "policy_status",
    "instrument_type",
    "binding",
    "regulated_actor",
    "legal_ai_scope",
    "main_requirements",
    "tlr_focus",
    "official_url",
    "secondary_source",
    "summary",
    "verification_status",
]

DATASETS = {
    "events": EVENTS_COLUMNS,
    "products": PRODUCTS_COLUMNS,
    "publications": PUBLICATIONS_COLUMNS,
    "policies": POLICIES_COLUMNS,
}

ID_PREFIX = {
    "events": "EVT",
    "products": "PRD",
    "publications": "PAP",
    "policies": "POL",
}

EVENT_TYPES = [
    "Product launch",
    "Institutional deployment",
    "Court or judicial use",
    "Legal AI failure",
    "Litigation or sanction",
    "Professional guidance",
    "Benchmark or dataset",
    "Industry development",
    "Other",
]
