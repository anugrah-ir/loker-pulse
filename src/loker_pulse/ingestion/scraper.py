"""Multi-portal Indonesian SWE job scraper built on python-jobspy."""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable, Sequence
from datetime import date, datetime
from typing import Any
from urllib.parse import urlparse

import duckdb
import pandas as pd
from jobspy import scrape_jobs
from loguru import logger
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from loker_pulse.config import get_settings
from loker_pulse.db import compute_job_uid, upsert_raw_jobs
from loker_pulse.ingestion.queries import DEFAULT_QUERIES, DEFAULT_SITES


def sanitize_http_url(url: str | None) -> str | None:
    """Allow only http/https URLs with a non-empty host; discard unsafe or invalid schemes."""
    if not url:
        return None
    cleaned = str(url).strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    return cleaned


def _clean_nullable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if pd.isna(value):
        return None
    return value


def _to_optional_str(value: Any) -> str | None:
    cleaned = _clean_nullable(value)
    if cleaned is None:
        return None
    text = str(cleaned).strip()
    return text or None


def _to_optional_float(value: Any) -> float | None:
    cleaned = _clean_nullable(value)
    if cleaned is None:
        return None
    try:
        num = float(cleaned)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) else num


def _to_optional_date(value: Any) -> date | None:
    cleaned = _clean_nullable(value)
    if cleaned is None:
        return None
    if isinstance(cleaned, datetime):
        return cleaned.date()
    if isinstance(cleaned, date):
        return cleaned
    if isinstance(cleaned, str):
        try:
            return date.fromisoformat(cleaned.strip()[:10])
        except ValueError:
            return None
    return None


def _format_salary_raw(
    explicit_salary: str | None,
    min_amount: float | None,
    max_amount: float | None,
    currency: str | None,
    interval: str | None,
) -> str | None:
    if explicit_salary:
        return explicit_salary
    if min_amount is None and max_amount is None:
        return None

    def _fmt(val: float | None) -> str:
        if val is None:
            return "?"
        return str(int(val)) if val.is_integer() else f"{val:g}"

    parts: list[str] = []
    if currency:
        parts.append(currency)
    if min_amount is not None and max_amount is not None:
        parts.append(f"{_fmt(min_amount)} - {_fmt(max_amount)}")
    else:
        parts.append(_fmt(min_amount if min_amount is not None else max_amount))
    if interval:
        parts.append(f"({interval})")
    return " ".join(parts)


def dataframe_to_raw_records(
    df: pd.DataFrame,
    search_term: str,
    fallback_site: str | None = None,
) -> list[dict[str, Any]]:
    """Transform a JobSpy DataFrame into normalized dictionaries for ``raw_jobs``."""
    if df.empty:
        return []

    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        source = _to_optional_str(row.get("site")) or fallback_site or "unknown"
        source = source.lower()
        source_job_id = _to_optional_str(row.get("id"))
        url = sanitize_http_url(_to_optional_str(row.get("job_url")))
        title = _to_optional_str(row.get("title")) or "Untitled Role"
        company = _to_optional_str(row.get("company"))
        location = _to_optional_str(row.get("location"))

        min_amount = _to_optional_float(row.get("min_amount"))
        max_amount = _to_optional_float(row.get("max_amount"))
        currency = _to_optional_str(row.get("currency"))
        interval = _to_optional_str(row.get("interval"))
        explicit_salary = _to_optional_str(row.get("salary_raw") or row.get("salary"))
        salary_raw = _format_salary_raw(
            explicit_salary, min_amount, max_amount, currency, interval
        )

        job_uid = compute_job_uid(
            source=source,
            source_job_id=source_job_id,
            url=url,
            title=title,
            company=company or "",
        )

        records.append(
            {
                "job_uid": job_uid,
                "source": source,
                "source_job_id": source_job_id,
                "search_term": search_term,
                "url": url,
                "title": title,
                "company": company,
                "location": location,
                "salary_raw": salary_raw,
                "min_amount": min_amount,
                "max_amount": max_amount,
                "currency": currency,
                "interval": interval,
                "posted_at": _to_optional_date(row.get("date_posted")),
                "description_raw": _to_optional_str(row.get("description")),
            }
        )

    return records


class _ScrapeCancelledError(RuntimeError):
    """Internal signal raised when a scrape retry wait is interrupted by stop_event."""


def _invoke_scrape_with_retry(
    scrape_fn: Callable[..., pd.DataFrame],
    *,
    site_name: list[str],
    search_term: str,
    results_per_query: int,
    hours_old: int,
    max_retries: int,
    stop_event: threading.Event | None = None,
) -> pd.DataFrame:
    def _should_retry(exc: BaseException) -> bool:
        if stop_event is not None and stop_event.is_set():
            return False
        return not isinstance(exc, (_ScrapeCancelledError, ValueError, TypeError))

    def _sleep(delay: float) -> None:
        if _sleep_with_stop(delay, stop_event):
            raise _ScrapeCancelledError("Scrape cancelled during retry backoff.")

    retrying = Retrying(
        stop=stop_after_attempt(max(1, max_retries)),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_should_retry),
        sleep=_sleep,
        reraise=True,
    )
    for attempt in retrying:
        with attempt:
            if stop_event is not None and stop_event.is_set():
                raise _ScrapeCancelledError("Scrape cancelled.")
            return scrape_fn(
                site_name=site_name,
                search_term=search_term,
                location="Indonesia",
                country_indeed="Indonesia",
                results_wanted=results_per_query,
                hours_old=hours_old,
                linkedin_fetch_description=True,
            )
    raise RuntimeError("Unreachable retry termination")


def _sleep_with_stop(delay: float, stop_event: threading.Event | None) -> bool:
    """Sleep for ``delay`` seconds; return True if interrupted by ``stop_event``."""
    if stop_event is not None:
        return stop_event.wait(delay)
    time.sleep(delay)
    return False


def scrape_indonesia_jobs(
    conn: duckdb.DuckDBPyConnection,
    queries: Sequence[str] | None = None,
    sites: Sequence[str] | None = None,
    results_per_query: int = 50,
    hours_old: int = 168,
    min_delay_sec: float | None = None,
    max_delay_sec: float | None = None,
    scrape_fn: Callable[..., pd.DataFrame] | None = None,
    max_retries: int = 3,
    progress_callback: Callable[[int, int, str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, int]:
    """Scrape Indonesian SWE job postings across configured boards and upsert to DuckDB."""
    settings = get_settings()
    query_list = list(queries) if queries is not None else list(DEFAULT_QUERIES)
    site_list = [s.strip().lower() for s in (sites if sites is not None else DEFAULT_SITES)]
    eff_min_delay = settings.scrape_delay_min_sec if min_delay_sec is None else min_delay_sec
    eff_max_delay = settings.scrape_delay_max_sec if max_delay_sec is None else max_delay_sec
    callable_scrape = scrape_jobs if scrape_fn is None else scrape_fn

    summary = {
        "queries_run": 0,
        "queries_failed": 0,
        "fetched": 0,
        "inserted": 0,
        "skipped": 0,
    }

    total_queries = len(query_list)
    for idx, query in enumerate(query_list):
        if stop_event is not None and stop_event.is_set():
            logger.info("Scrape cancelled after {} of {} queries.", idx, total_queries)
            break

        if progress_callback is not None:
            progress_callback(
                idx,
                total_queries,
                f"Scraping '{query}' across {', '.join(site_list)}",
            )

        summary["queries_run"] += 1
        logger.info("Scraping query='{}' across sites={}", query, site_list)

        query_frames: list[pd.DataFrame] = []
        try:
            df = _invoke_scrape_with_retry(
                callable_scrape,
                site_name=site_list,
                search_term=query,
                results_per_query=results_per_query,
                hours_old=hours_old,
                max_retries=max_retries,
                stop_event=stop_event,
            )
            if isinstance(df, pd.DataFrame) and not df.empty:
                query_frames.append(df)
            if isinstance(df, pd.DataFrame) and df.attrs.get("errors"):
                logger.warning("Partial portal errors for '{}': {}", query, df.attrs["errors"])
        except _ScrapeCancelledError:
            logger.info("Scrape cancelled during query '{}'.", query)
            break
        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                logger.info("Scrape cancelled during query '{}'.", query)
                break
            logger.warning("Multi-site scrape failed for '{}': {}", query, exc)
            if len(site_list) > 1:
                any_succeeded = False
                for single_site in site_list:
                    if stop_event is not None and stop_event.is_set():
                        break
                    try:
                        site_df = _invoke_scrape_with_retry(
                            callable_scrape,
                            site_name=[single_site],
                            search_term=query,
                            results_per_query=results_per_query,
                            hours_old=hours_old,
                            max_retries=max_retries,
                            stop_event=stop_event,
                        )
                        any_succeeded = True
                        if isinstance(site_df, pd.DataFrame) and not site_df.empty:
                            query_frames.append(site_df)
                    except _ScrapeCancelledError:
                        break
                    except Exception as site_exc:
                        logger.error(
                            "Scrape failed for site='{}' query='{}': {}",
                            single_site,
                            query,
                            site_exc,
                        )
                if not any_succeeded and not (stop_event is not None and stop_event.is_set()):
                    summary["queries_failed"] += 1
            else:
                summary["queries_failed"] += 1

        for frame in query_frames:
            records = dataframe_to_raw_records(frame, search_term=query)
            summary["fetched"] += len(records)
            inserted, skipped = upsert_raw_jobs(conn, records)
            summary["inserted"] += inserted
            summary["skipped"] += skipped
            logger.info(
                "Upserted query='{}': fetched={}, inserted={}, skipped={}",
                query,
                len(records),
                inserted,
                skipped,
            )

        if progress_callback is not None:
            progress_callback(idx + 1, total_queries, f"Finished query '{query}'")

        if idx < total_queries - 1 and eff_max_delay > 0:
            delay = random.uniform(eff_min_delay, eff_max_delay)
            if _sleep_with_stop(delay, stop_event):
                logger.info("Scrape cancelled during delay after query '{}'.", query)
                break

    return summary
