"""Extensible adapters for importing local Indonesian job board JSON payloads.

Supports Glints, Kalibrr, and Dealls exported listing snapshots (API responses or
JSON files) without hardcoding brittle anti-bot bypass logic.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import duckdb

from loker_pulse.db import compute_job_uid, upsert_raw_jobs
from loker_pulse.ingestion.scraper import _format_salary_raw, sanitize_http_url

SUPPORTED_LOCAL_PORTALS: Final[tuple[str, ...]] = ("glints", "kalibrr", "dealls")


def _to_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _make_record(
    *,
    source: str,
    source_job_id: str | None,
    url: str | None,
    title: str | None,
    company: str | None,
    location: str | None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    currency: str | None = None,
    interval: str | None = None,
    posted_at: date | None = None,
    description_raw: str | None = None,
    search_term: str | None = None,
) -> dict[str, Any]:
    clean_title = (title or "").strip() or "Untitled Role"
    clean_company = (company or "").strip() or None
    clean_url = sanitize_http_url(url)
    clean_id = str(source_job_id).strip() if source_job_id is not None else None
    job_uid = compute_job_uid(
        source=source,
        source_job_id=clean_id,
        url=clean_url,
        title=clean_title,
        company=clean_company or "",
    )
    salary_raw = _format_salary_raw(None, min_amount, max_amount, currency, interval)
    return {
        "job_uid": job_uid,
        "source": source,
        "source_job_id": clean_id,
        "search_term": search_term or f"import:{source}",
        "url": clean_url,
        "title": clean_title,
        "company": clean_company,
        "location": (location or "").strip() or None,
        "salary_raw": salary_raw,
        "min_amount": min_amount,
        "max_amount": max_amount,
        "currency": (currency or "").strip() or None,
        "interval": (interval or "").strip() or None,
        "posted_at": posted_at,
        "description_raw": (description_raw or "").strip() or None,
    }


def _parse_glints_item(item: Mapping[str, Any]) -> dict[str, Any]:
    company_obj = item.get("company")
    company = company_obj.get("name") if isinstance(company_obj, Mapping) else item.get("company")
    loc_obj = item.get("location")
    location = loc_obj.get("name") if isinstance(loc_obj, Mapping) else item.get("location")
    salaries = item.get("salaries")
    min_amt: float | None = None
    max_amt: float | None = None
    currency: str | None = None
    if isinstance(salaries, Sequence) and salaries and isinstance(salaries[0], Mapping):
        first = salaries[0]
        min_amt = _to_float(first.get("minAmount"))
        max_amt = _to_float(first.get("maxAmount"))
        currency = str(first.get("currencyCode") or "IDR")
    return _make_record(
        source="glints",
        source_job_id=str(item["id"]) if item.get("id") is not None else None,
        url=item.get("url"),
        title=item.get("title"),
        company=str(company) if company else None,
        location=str(location) if location else None,
        min_amount=min_amt,
        max_amount=max_amt,
        currency=currency if min_amt is not None or max_amt is not None else None,
        interval="monthly" if min_amt is not None or max_amt is not None else None,
        posted_at=_to_date(item.get("createdAt") or item.get("updatedAt")),
        description_raw=item.get("description"),
    )


def _parse_kalibrr_item(item: Mapping[str, Any]) -> dict[str, Any]:
    google_loc = item.get("google_location")
    location: str | None = None
    if isinstance(google_loc, Mapping):
        comps = google_loc.get("address_components")
        if isinstance(comps, Mapping):
            location = str(comps.get("city") or comps.get("region") or "") or None
    if location is None and item.get("location"):
        location = str(item["location"])
    min_amt = _to_float(item.get("base_salary"))
    max_amt = _to_float(item.get("maximum_salary"))
    currency = item.get("salary_currency")
    interval = item.get("salary_interval") or (
        "monthly" if min_amt is not None or max_amt is not None else None
    )
    return _make_record(
        source="kalibrr",
        source_job_id=str(item["id"]) if item.get("id") is not None else None,
        url=item.get("url"),
        title=item.get("name") or item.get("title"),
        company=item.get("company_name"),
        location=location,
        min_amount=min_amt,
        max_amount=max_amt,
        currency=str(currency) if currency else None,
        interval=str(interval) if interval else None,
        posted_at=_to_date(item.get("activation_date") or item.get("created_at")),
        description_raw=item.get("description"),
    )


def _parse_dealls_item(item: Mapping[str, Any]) -> dict[str, Any]:
    company_obj = item.get("company")
    company = company_obj.get("name") if isinstance(company_obj, Mapping) else item.get("company")
    salary_obj = item.get("salaryRange")
    min_amt: float | None = None
    max_amt: float | None = None
    currency: str | None = None
    if isinstance(salary_obj, Mapping):
        min_amt = _to_float(salary_obj.get("min"))
        max_amt = _to_float(salary_obj.get("max"))
        currency = str(salary_obj.get("currency") or "IDR")
    raw_url = item.get("url")
    if not raw_url and item.get("slug"):
        raw_url = f"https://dealls.com/loker/{str(item['slug']).strip().lstrip('/')}"
    return _make_record(
        source="dealls",
        source_job_id=str(item["id"]) if item.get("id") is not None else None,
        url=raw_url,
        title=item.get("role") or item.get("title"),
        company=str(company) if company else None,
        location=item.get("city") or item.get("location"),
        min_amount=min_amt,
        max_amount=max_amt,
        currency=currency if min_amt is not None or max_amt is not None else None,
        interval="monthly" if min_amt is not None or max_amt is not None else None,
        posted_at=_to_date(item.get("publishedAt") or item.get("createdAt")),
        description_raw=item.get("description"),
    )


_PORTAL_PARSERS: Final[dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]]] = {
    "glints": _parse_glints_item,
    "kalibrr": _parse_kalibrr_item,
    "dealls": _parse_dealls_item,
}


def parse_portal_payload(
    portal: str,
    payload: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Parse an exported list of job objects from Glints, Kalibrr, or Dealls."""
    key = portal.strip().lower()
    parser = _PORTAL_PARSERS.get(key)
    if parser is None:
        supported = ", ".join(SUPPORTED_LOCAL_PORTALS)
        raise ValueError(f"Unsupported portal '{portal}'. Supported portals: {supported}")
    return [parser(item) for item in payload if isinstance(item, Mapping)]


def ingest_portal_json(
    conn: duckdb.DuckDBPyConnection,
    portal: str,
    payload: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Parse and upsert local portal records into ``raw_jobs`` idempotently."""
    records = parse_portal_payload(portal, payload)
    inserted, skipped = upsert_raw_jobs(conn, records)
    return {"fetched": len(records), "inserted": inserted, "skipped": skipped}


def ingest_local_portal_file(
    conn: duckdb.DuckDBPyConnection,
    portal: str,
    json_path: str | Path,
) -> dict[str, int]:
    """Read a JSON array (or dict with a `jobs`/`data` list) and ingest into DuckDB."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = raw.get("jobs") or raw.get("data") or []
    else:
        raise ValueError("Expected a JSON array of job listings or an object with 'jobs'/'data'.")
    return ingest_portal_json(conn, portal, items)
