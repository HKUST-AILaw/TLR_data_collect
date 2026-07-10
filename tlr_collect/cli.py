from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("tlr_collect")


def cmd_init(_: argparse.Namespace) -> int:
    from tlr_collect.export import init_templates

    init_templates()
    return 0


def cmd_collect_publications(args: argparse.Namespace) -> int:
    from tlr_collect.collectors.publications import collect_publications

    collect_publications(
        max_pages=getattr(args, "max_pages", 3),
        include_arxiv=not getattr(args, "no_arxiv", False),
        limit=getattr(args, "limit", None),
    )
    return 0


def cmd_collect_events(args: argparse.Namespace) -> int:
    from tlr_collect.collectors.events import collect_events

    source = getattr(args, "source", None)
    collect_events(
        source=Path(source) if source else None,
        limit=getattr(args, "limit", None),
    )
    return 0


def cmd_collect_policies(args: argparse.Namespace) -> int:
    from tlr_collect.collectors.policies import collect_policies

    manual = getattr(args, "manual", None)
    collect_policies(
        manual_csv=Path(manual) if manual else None,
        expand_timelines=getattr(args, "expand_timelines", False),
        limit=getattr(args, "limit", None),
    )
    return 0


def cmd_discover_products(args: argparse.Namespace) -> int:
    from tlr_collect.discover_products import discover_products

    discover_products(
        use_serpapi=not args.no_serpapi,
        use_seeds=not args.no_seeds,
        fetch_pages=not args.no_fetch,
        limit_urls=args.limit_urls,
    )
    return 0


def cmd_enrich_products(args: argparse.Namespace) -> int:
    from tlr_collect.enrich_products import enrich_products

    enrich_products(
        use_llm=not args.no_llm,
        use_llm_screen=not args.no_llm_screen,
        refresh_empty=not args.no_refresh_empty,
        require_launch_date=not args.keep_missing_dates,
        limit=args.limit,
        refetch_missing=not args.no_refetch,
    )
    return 0


def cmd_collect_products(args: argparse.Namespace) -> int:
    from tlr_collect.collectors.products import collect_products

    manual = getattr(args, "manual", None)
    collect_products(
        manual_csv=Path(manual) if manual else None,
        limit=getattr(args, "limit", None),
    )
    return 0


def cmd_collect_all(args: argparse.Namespace) -> int:
    cmd_collect_publications(args)
    cmd_collect_events(args)
    cmd_collect_policies(args)
    cmd_collect_products(args)
    return 0


def cmd_enrich_events(args: argparse.Namespace) -> int:
    from tlr_collect.enrich_events import enrich_events

    enrich_events(
        use_llm=not args.no_llm,
        refresh_heuristics=not args.no_refresh_heuristics,
        limit=args.limit,
    )
    return 0


def cmd_scrape_policies(args: argparse.Namespace) -> int:
    from tlr_collect.scrape_policies import scrape_policies_staging

    scrape_policies_staging(
        fetch_descriptions=not args.no_descriptions,
        use_llm_dates=not args.no_llm_dates,
        limit=args.limit,
    )
    return 0


def cmd_enrich_policies(args: argparse.Namespace) -> int:
    if args.scrape_dpa:
        from tlr_collect.scrape_policies import scrape_policies_staging

        scrape_policies_staging(
            fetch_descriptions=not args.no_descriptions,
            use_llm_dates=not args.no_llm_dates,
            limit=args.limit,
        )

    from tlr_collect.enrich_policies import enrich_policies

    enrich_policies(
        use_llm=not args.no_llm,
        use_llm_screen=not args.no_llm_screen,
        refresh_placeholders=not args.no_refresh_placeholders,
        limit=args.limit,
    )
    return 0


def cmd_enrich_publications(args: argparse.Namespace) -> int:
    from tlr_collect.enrich_publications import enrich_publications

    enrich_publications(
        use_llm=not args.no_llm,
        classify=args.classify,
        refresh_empty=not args.no_refresh_empty,
        limit=args.limit,
        only_missing_key_result=args.only_missing_key_result,
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from tlr_collect.export import export_all

    export_all(dedupe=not args.no_dedupe)
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from tlr_collect.config import STAGING_DIR
    from tlr_collect.figures import figure3_sankey, generate_all_figures

    pub_path = Path(args.publications) if args.publications else None
    sample_path = Path(args.save_sample) if getattr(args, "save_sample", None) else None
    if args.only == "figure3":
        out = Path(args.output) if args.output else None
        if args.sample_target and sample_path is None:
            sample_path = STAGING_DIR / "03_publications_figure3_sample.csv"
        figure3_sankey(
            out,
            publications=pub_path,
            sample_n=args.sample,
            sample_target=args.sample_target,
            sample_seed=args.seed,
            save_sample=sample_path,
        )
        return 0
    generate_all_figures(publications=pub_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TLR 2026 data collection CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Create empty Excel templates in data/staging/")

    cp = sub.add_parser("collect-publications", help="Recall papers via OpenAlex + arXiv")
    cp.add_argument("--max-pages", type=int, default=3)
    cp.add_argument("--no-arxiv", action="store_true")
    cp.add_argument("--limit", type=int, help="Stop after N publication candidates (smoke test)")

    ce = sub.add_parser("collect-events", help="Filter AIID snapshot for legal incidents")
    ce.add_argument("--source", help="Path to AIID incidents.csv")
    ce.add_argument("--limit", type=int, help="Keep first N event candidates in staging")

    ee = sub.add_parser("enrich-events", help="AIID rule-fill + optional LLM for events staging")
    ee.add_argument("--no-llm", action="store_true", help="Only apply AIID rule enrichment")
    ee.add_argument(
        "--no-refresh-heuristics",
        action="store_true",
        help="LLM fills only empty fields, keep script heuristics",
    )
    ee.add_argument("--limit", type=int, help="Process first N rows only")

    ep = sub.add_parser(
        "enrich-policies",
        help="Rule screen + optional LLM screen/enrich for policies staging",
    )
    ep.add_argument("--no-llm", action="store_true", help="Only apply rule-based screening")
    ep.add_argument(
        "--no-llm-screen",
        action="store_true",
        help="Skip LLM include/exclude; still enrich if LLM enabled",
    )
    ep.add_argument(
        "--no-refresh-placeholders",
        action="store_true",
        help="LLM fills only empty fields, keep placeholder summary/issuing_body",
    )
    ep.add_argument("--limit", type=int, help="Process first N rows only")
    ep.add_argument(
        "--scrape-dpa",
        action="store_true",
        help="Scrape DPA intervention pages before screen/enrich (dates, descriptions, official URLs)",
    )
    ep.add_argument(
        "--no-descriptions",
        action="store_true",
        help="With --scrape-dpa: skip per-event description fetches (faster)",
    )
    ep.add_argument(
        "--no-llm-dates",
        action="store_true",
        help="With --scrape-dpa: use rule-based dates only, skip LLM date review",
    )

    sp = sub.add_parser(
        "scrape-policies",
        help="Scrape DPA pages to fix dates, fill descriptions, and set official URLs",
    )
    sp.add_argument("--limit", type=int, help="Process first N rows only")
    sp.add_argument(
        "--no-descriptions",
        action="store_true",
        help="Skip per-event description fetches (faster)",
    )
    sp.add_argument(
        "--no-llm-dates",
        action="store_true",
        help="Use rule-based dates only, skip LLM date review for ambiguous cases",
    )

    cpol = sub.add_parser(
        "collect-policies",
        help="DPA API (GTA /api/v1/dpa/events/) + manual CSV in data/raw/policies/",
    )
    cpol.add_argument("--manual", help="Extra policies CSV/xlsx")
    cpol.add_argument(
        "--expand-timelines",
        action="store_true",
        help="Re-query DPA per intervention for full timeline (slower, more API calls)",
    )
    cpol.add_argument("--limit", type=int, help="Max DPA events to fetch / rows to keep in staging")

    cprod = sub.add_parser("collect-products", help="Seed products + manual CSV")
    cprod.add_argument("--manual", help="Extra products CSV/xlsx")
    cprod.add_argument("--limit", type=int, help="Keep first N product rows in staging")

    dprod = sub.add_parser(
        "discover-products",
        help="SerpAPI + LawNext/CodeX seeds → fetch pages → staging candidates",
    )
    dprod.add_argument("--no-serpapi", action="store_true", help="Skip SerpAPI URL discovery")
    dprod.add_argument("--no-seeds", action="store_true", help="Skip directory seed link discovery")
    dprod.add_argument("--no-fetch", action="store_true", help="Only collect URLs, do not fetch page text")
    dprod.add_argument("--limit-urls", type=int, help="Process at most N newly discovered URLs")

    eprod = sub.add_parser(
        "enrich-products",
        help="Rule screen + LLM screen/enrich for products staging",
    )
    eprod.add_argument("--no-llm", action="store_true", help="Only apply rule-based screening")
    eprod.add_argument(
        "--no-llm-screen",
        action="store_true",
        help="Skip LLM include/exclude; still enrich if LLM enabled",
    )
    eprod.add_argument(
        "--no-refresh-empty",
        action="store_true",
        help="LLM fills only empty fields",
    )
    eprod.add_argument(
        "--keep-missing-dates",
        action="store_true",
        help="Keep rows without a confirmed 2026H1 launch_date (default: move to excluded)",
    )
    eprod.add_argument(
        "--no-refetch",
        action="store_true",
        help="Do not fetch missing source/official URLs before enrich",
    )
    eprod.add_argument("--limit", type=int, help="Process first N rows only")

    ca = sub.add_parser("collect-all", help="Run all collectors")
    ca.add_argument("--limit", type=int, help="Max rows per dataset in staging (smoke test)")
    ca.add_argument("--max-pages", type=int, default=3, help="OpenAlex pages (publications only)")
    ca.add_argument("--no-arxiv", action="store_true", help="Skip arXiv (publications only)")

    ex = sub.add_parser("export", help="Dedupe staging → data/final/")
    ex.add_argument("--no-dedupe", action="store_true")

    epub = sub.add_parser(
        "enrich-publications",
        help="OpenAlex affiliation + rule code/data + LLM key_result/classify for publication staging",
    )
    epub.add_argument("--no-llm", action="store_true", help="Skip LLM key_result / classify")
    epub.add_argument(
        "--only-missing-key-result",
        action="store_true",
        help="Only call the LLM for rows where key_result is empty; skip OpenAlex, code/data, and classify",
    )
    epub.add_argument(
        "--classify",
        action="store_true",
        help="LLM classify legal_task, technical_method, trustworthiness_focus, models, dataset, etc.",
    )
    epub.add_argument(
        "--no-refresh-empty",
        action="store_true",
        help="Overwrite existing field values (default: fill empty only)",
    )
    epub.add_argument("--limit", type=int, help="Process first N rows only")

    fg = sub.add_parser("figures", help="Generate Figure 1–4 from final tables")
    fg.add_argument(
        "--only",
        choices=["figure3"],
        help="Generate a single figure only",
    )
    fg.add_argument(
        "--publications",
        type=Path,
        help="Publications CSV/xlsx for Figure 3 (skip data/final)",
    )
    fg.add_argument("--output", type=Path, help="Output path for --only figure3")
    fg.add_argument(
        "--sample-target",
        action="store_true",
        help="Randomly sample 35–70 papers for Figure 3 (draft preview)",
    )
    fg.add_argument("--sample", type=int, help="Sample exactly N papers (overrides --sample-target range)")
    fg.add_argument("--seed", type=int, default=42, help="Random seed for --sample-target / --sample")
    fg.add_argument(
        "--save-sample",
        type=Path,
        help="Write sampled publications CSV (default: staging/03_publications_figure3_sample.csv when sampling)",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    handlers = {
        "init": cmd_init,
        "collect-publications": cmd_collect_publications,
        "collect-events": cmd_collect_events,
        "enrich-events": cmd_enrich_events,
        "enrich-policies": cmd_enrich_policies,
        "scrape-policies": cmd_scrape_policies,
        "collect-policies": cmd_collect_policies,
        "collect-products": cmd_collect_products,
        "discover-products": cmd_discover_products,
        "enrich-products": cmd_enrich_products,
        "collect-all": cmd_collect_all,
        "enrich-publications": cmd_enrich_publications,
        "export": cmd_export,
        "figures": cmd_figures,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
