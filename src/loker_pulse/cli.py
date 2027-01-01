"""Typer CLI entrypoint for the LokerPulse ETL pipeline and demo seeder."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from loker_pulse.config import get_settings
from loker_pulse.db import get_connection, init_db, init_schema
from loker_pulse.extraction.extractor import (
    FatalExtractionError,
    MissingAPIKeyError,
    extract_pending_jobs,
)
from loker_pulse.ingestion.local_portals import ingest_local_portal_file
from loker_pulse.ingestion.scraper import scrape_indonesia_jobs
from loker_pulse.processing.deduplicator import run_clean_pipeline
from loker_pulse.seed import seed_demo_data

app = typer.Typer(
    name="loker-pulse",
    help="Indonesian Software Engineering job market intelligence pipeline.",
    no_args_is_help=True,
)


def _parse_list_option(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    parsed: list[str] = []
    for raw in values:
        for part in raw.split(","):
            item = part.strip()
            if item:
                parsed.append(item)
    return parsed or None


def _resolve_db_path(db_path: Path | None) -> Path:
    return get_settings().db_path if db_path is None else db_path


@app.command("init-db")
def init_db_cmd(
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Initialize DuckDB schema tables idempotently."""
    target = _resolve_db_path(db_path)
    init_db(target)
    typer.echo(f"Initialized DuckDB database at {target}")


@app.command("scrape")
def scrape_cmd(
    sites: Annotated[
        list[str] | None,
        typer.Option(
            "--sites",
            help="Job boards to scrape (repeatable or comma-separated: linkedin,indeed,seek).",
        ),
    ] = None,
    queries: Annotated[
        list[str] | None,
        typer.Option(
            "--queries",
            help="Search terms to scrape (repeatable or comma-separated).",
        ),
    ] = None,
    results_per_query: Annotated[
        int,
        typer.Option("--results-per-query", min=1, help="Max results requested per query."),
    ] = 50,
    hours_old: Annotated[
        int,
        typer.Option("--hours-old", min=1, help="Filter postings newer than N hours."),
    ] = 168,
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Scrape Indonesian SWE job postings from LinkedIn, Indeed, and JobStreet."""
    target = _resolve_db_path(db_path)
    with get_connection(target) as conn:
        init_schema(conn)
        summary = scrape_indonesia_jobs(
            conn,
            queries=_parse_list_option(queries),
            sites=_parse_list_option(sites),
            results_per_query=results_per_query,
            hours_old=hours_old,
        )
    typer.echo(
        "Scrape complete: "
        f"queries_run={summary['queries_run']}, "
        f"queries_failed={summary['queries_failed']}, "
        f"fetched={summary['fetched']}, "
        f"inserted={summary['inserted']}, "
        f"skipped={summary['skipped']}"
    )


@app.command("clean")
def clean_cmd(
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Deduplicate raw_jobs and normalize salaries into clean_jobs."""
    settings = get_settings()
    target = settings.db_path if db_path is None else db_path
    with get_connection(target) as conn:
        init_schema(conn)
        stats = run_clean_pipeline(conn, usd_to_idr=settings.usd_to_idr_rate)
    typer.echo(
        "Clean complete: "
        f"raw={stats['raw_count']}, "
        f"kept={stats['kept_count']}, "
        f"duplicates_removed={stats['duplicates_removed']}"
    )


@app.command("extract")
def extract_cmd(
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="Maximum unextracted jobs to process."),
    ] = 100,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", min=1, help="Number of jobs per DuckDB upsert batch."),
    ] = 10,
    max_workers: Annotated[
        int,
        typer.Option("--max-workers", min=1, max=16, help="Concurrent LLM extraction workers."),
    ] = 1,
    retry_failed: Annotated[
        bool,
        typer.Option(
            "--retry-failed",
            help="Reset failed and dead-letter extraction rows so they are retried.",
        ),
    ] = False,
    include_non_swe: Annotated[
        bool,
        typer.Option(
            "--include-non-swe",
            help="Include listings flagged as non-SWE during cleaning.",
        ),
    ] = False,
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Extract structured attributes from clean_jobs using the configured LLM provider."""
    settings = get_settings()
    target = settings.db_path if db_path is None else db_path
    with get_connection(target) as conn:
        init_schema(conn)
        try:
            summary = extract_pending_jobs(
                conn,
                limit=limit,
                batch_size=batch_size,
                settings=settings,
                max_workers=max_workers,
                retry_failed=retry_failed,
                include_non_swe=include_non_swe,
            )
        except (MissingAPIKeyError, FatalExtractionError) as exc:
            logger.error("{}", exc)
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from None
    typer.echo(
        "Extraction complete: "
        f"pending={summary['pending']}, "
        f"extracted={summary['extracted']}, "
        f"failed={summary['failed']}"
    )


@app.command("run-all")
def run_all_cmd(
    sites: Annotated[
        list[str] | None,
        typer.Option("--sites", help="Job boards to scrape."),
    ] = None,
    queries: Annotated[
        list[str] | None,
        typer.Option("--queries", help="Search terms to scrape."),
    ] = None,
    results_per_query: Annotated[
        int,
        typer.Option("--results-per-query", min=1, help="Max results requested per query."),
    ] = 50,
    hours_old: Annotated[
        int,
        typer.Option("--hours-old", min=1, help="Filter postings newer than N hours."),
    ] = 168,
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="Maximum unextracted jobs to process."),
    ] = 100,
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", min=1, help="Number of jobs per DuckDB upsert batch."),
    ] = 10,
    max_workers: Annotated[
        int,
        typer.Option("--max-workers", min=1, max=16, help="Concurrent LLM extraction workers."),
    ] = 1,
    retry_failed: Annotated[
        bool,
        typer.Option(
            "--retry-failed",
            help="Reset failed and dead-letter extraction rows so they are retried.",
        ),
    ] = False,
    include_non_swe: Annotated[
        bool,
        typer.Option(
            "--include-non-swe",
            help="Include listings flagged as non-SWE during cleaning.",
        ),
    ] = False,
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Run the full pipeline end-to-end: init-db -> scrape -> clean -> extract."""
    settings = get_settings()
    target = settings.db_path if db_path is None else db_path
    with get_connection(target) as conn:
        init_schema(conn)
        scrape_summary = scrape_indonesia_jobs(
            conn,
            queries=_parse_list_option(queries),
            sites=_parse_list_option(sites),
            results_per_query=results_per_query,
            hours_old=hours_old,
        )
        clean_stats = run_clean_pipeline(conn, usd_to_idr=settings.usd_to_idr_rate)
        try:
            extract_summary = extract_pending_jobs(
                conn,
                limit=limit,
                batch_size=batch_size,
                settings=settings,
                max_workers=max_workers,
                retry_failed=retry_failed,
                include_non_swe=include_non_swe,
            )
        except (MissingAPIKeyError, FatalExtractionError) as exc:
            logger.error("{}", exc)
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from None

    typer.echo(
        "Pipeline complete: "
        f"inserted={scrape_summary['inserted']}, "
        f"kept={clean_stats['kept_count']}, "
        f"extracted={extract_summary['extracted']}"
    )


@app.command("seed-demo")
def seed_demo_cmd(
    count: Annotated[
        int,
        typer.Option("--count", min=1, help="Number of synthetic demo jobs to generate."),
    ] = 150,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for deterministic demo generation."),
    ] = 42,
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Populate DuckDB with realistic synthetic Indonesian tech jobs for dashboard preview."""
    target = _resolve_db_path(db_path)
    with get_connection(target) as conn:
        init_schema(conn)
        result = seed_demo_data(conn, count=count, random_seed=seed)
    typer.echo(
        f"Seeded {result['seeded_count']} synthetic jobs into {target} "
        f"(raw_inserted={result['raw_inserted']}, raw_skipped={result['raw_skipped']})"
    )


@app.command("import-portal")
def import_portal_cmd(
    portal: Annotated[
        str,
        typer.Option("--portal", help="Local portal name: glints, kalibrr, or dealls."),
    ],
    file: Annotated[
        Path,
        typer.Option("--file", exists=True, dir_okay=False, help="Path to exported JSON listings."),
    ],
    db_path: Annotated[
        Path | None,
        typer.Option("--db-path", help="Override DuckDB database path."),
    ] = None,
) -> None:
    """Import exported Glints, Kalibrr, or Dealls JSON job listings into raw_jobs."""
    target = _resolve_db_path(db_path)
    with get_connection(target) as conn:
        init_schema(conn)
        try:
            summary = ingest_local_portal_file(conn, portal=portal, json_path=file)
        except ValueError as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from None
    typer.echo(
        f"Imported {portal}: "
        f"fetched={summary['fetched']}, "
        f"inserted={summary['inserted']}, "
        f"skipped={summary['skipped']}"
    )


if __name__ == "__main__":
    app()
