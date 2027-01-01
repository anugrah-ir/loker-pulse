"""Company/city normalization and exact + fuzzy cross-portal job deduplication."""

from __future__ import annotations

import html
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import duckdb
from loguru import logger
from rapidfuzz import fuzz

from loker_pulse.db import upsert_clean_jobs
from loker_pulse.processing.relevance import is_swe_relevant
from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

_COMPANY_STOP_WORDS = frozenset(
    {
        "pt",
        "cv",
        "tbk",
        "persero",
        "indonesia",
        "ltd",
        "pte",
        "inc",
        "llc",
        "corp",
        "co",
        "limited",
        "gmbh",
    }
)

_CITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:jakarta|dki\s+jakarta)\b", re.IGNORECASE), "Jakarta"),
    (re.compile(r"\b(?:tangerang|bsd)\b", re.IGNORECASE), "Tangerang"),
    (re.compile(r"\bbekasi\b", re.IGNORECASE), "Bekasi"),
    (re.compile(r"\bdepok\b", re.IGNORECASE), "Depok"),
    (re.compile(r"\bbogor\b", re.IGNORECASE), "Bogor"),
    (re.compile(r"\bbandung\b", re.IGNORECASE), "Bandung"),
    (re.compile(r"\bsurabaya\b", re.IGNORECASE), "Surabaya"),
    (re.compile(r"\b(?:yogyakarta|jogja|sleman|bantul)\b", re.IGNORECASE), "Yogyakarta"),
    (re.compile(r"\b(?:bali|denpasar|badung|ubud|canggu|gianyar)\b", re.IGNORECASE), "Bali"),
    (re.compile(r"\bsemarang\b", re.IGNORECASE), "Semarang"),
    (re.compile(r"\bmedan\b", re.IGNORECASE), "Medan"),
    (re.compile(r"\bbatam\b", re.IGNORECASE), "Batam"),
    (re.compile(r"\bmalang\b", re.IGNORECASE), "Malang"),
    (re.compile(r"\bmakassar\b", re.IGNORECASE), "Makassar"),
    (re.compile(r"\b(?:remote|wfh|work\s+from\s+home)\b", re.IGNORECASE), "Remote"),
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")


def normalize_company_name(company: str | None) -> str:
    """Normalize a company name by lowercasing and removing corporate suffixes/prefixes."""
    if not company:
        return ""
    cleaned = _PUNCT_RE.sub(" ", company.lower())
    tokens = [tok for tok in cleaned.split() if tok not in _COMPANY_STOP_WORDS]
    if not tokens:
        fallback = _WS_RE.sub(" ", cleaned).strip()
        return fallback
    return " ".join(tokens)


def normalize_city(location: str | None) -> str:
    """Map raw location strings to standardized Indonesian city labels."""
    if not location or not location.strip():
        return "Remote/Other"
    for pattern, canonical_city in _CITY_PATTERNS:
        if pattern.search(location):
            return canonical_city
    return "Remote/Other"


def clean_text(text: str | None) -> str:
    """Strip HTML artifacts and normalize excessive whitespace."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WS_RE.sub(" ", without_tags).strip()


def _richness_key(record: Mapping[str, Any]) -> tuple[int, int, int, str]:
    has_salary = int(
        record["salary_min_idr_mo"] is not None or record["salary_max_idr_mo"] is not None
    )
    desc_len = len(record["description_clean"] or "")
    has_url = int(bool(record["url"]))
    # Prefer richest record; break ties deterministically by job_uid.
    return (has_salary, desc_len, has_url, str(record["job_uid"]))


def _to_clean_candidate(record: Mapping[str, Any], usd_to_idr: float) -> dict[str, Any]:
    salary_min, salary_max = parse_salary_to_idr_monthly(
        salary_raw=record.get("salary_raw"),
        min_amount=record.get("min_amount"),
        max_amount=record.get("max_amount"),
        currency=record.get("currency"),
        interval=record.get("interval"),
        usd_to_idr=usd_to_idr,
        description_raw=record.get("description_raw"),
    )
    cleaned_title = clean_text(record.get("title"))
    return {
        "job_uid": record["job_uid"],
        "source": record.get("source"),
        "url": record.get("url"),
        "title": cleaned_title,
        "company_normalized": normalize_company_name(record.get("company")),
        "city_normalized": normalize_city(record.get("location")),
        "salary_min_idr_mo": salary_min,
        "salary_max_idr_mo": salary_max,
        "posted_at": record.get("posted_at"),
        "description_clean": clean_text(record.get("description_raw")),
        "is_duplicate": False,
        "is_swe_relevant": is_swe_relevant(cleaned_title),
    }


def deduplicate_jobs(
    raw_records: Sequence[Mapping[str, Any]],
    usd_to_idr: float = 16200.0,
) -> tuple[list[dict[str, Any]], int]:
    """Normalize and deduplicate raw job records across portals.

    Returns ``(kept_clean_records, duplicate_count)``.
    """
    candidates = [_to_clean_candidate(rec, usd_to_idr) for rec in raw_records]
    candidates.sort(key=_richness_key, reverse=True)

    # Pass 1: exact match on (company_normalized, title_lower, city_normalized)
    seen_exact: set[tuple[str, ...]] = set()
    pass1_kept: list[dict[str, Any]] = []
    duplicates_removed = 0

    for cand in candidates:
        title_lower = cand["title"].lower()
        company_norm = cand["company_normalized"]
        city_norm = cand["city_normalized"]
        if company_norm:
            key: tuple[str, ...] = (company_norm, title_lower, city_norm)
        else:
            key = ("", title_lower, city_norm, cand["description_clean"][:200].lower())

        if key in seen_exact:
            duplicates_removed += 1
            continue
        seen_exact.add(key)
        pass1_kept.append(cand)

    # Pass 2: fuzzy title (>= 90%) + description prefix (>= 85%) within same company
    kept_by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
    final_kept: list[dict[str, Any]] = []

    for cand in pass1_kept:
        company_norm = cand["company_normalized"]
        if not company_norm:
            final_kept.append(cand)
            continue

        cand_title = cand["title"].lower()
        cand_desc_prefix = cand["description_clean"][:300].lower()

        is_fuzzy_dup = False
        for existing in kept_by_company[company_norm]:
            title_score = fuzz.token_sort_ratio(cand_title, existing["title"].lower())
            if title_score < 90:
                continue
            existing_prefix = existing["description_clean"][:300].lower()
            if cand_desc_prefix and existing_prefix:
                desc_score = fuzz.token_sort_ratio(cand_desc_prefix, existing_prefix)
                if desc_score >= 85:
                    is_fuzzy_dup = True
                    break

        if is_fuzzy_dup:
            duplicates_removed += 1
            continue

        kept_by_company[company_norm].append(cand)
        final_kept.append(cand)

    return final_kept, duplicates_removed


def run_clean_pipeline(
    conn: duckdb.DuckDBPyConnection,
    usd_to_idr: float = 16200.0,
) -> dict[str, int]:
    """Read ``raw_jobs``, normalize and deduplicate, and sync ``clean_jobs``."""
    raw_rows = conn.execute(
        """
        SELECT
            job_uid, source, url, title, company, location,
            salary_raw, min_amount, max_amount, currency, interval,
            posted_at, description_raw
        FROM raw_jobs
        ORDER BY scraped_at ASC, job_uid ASC
        """
    ).fetchall()

    columns = (
        "job_uid",
        "source",
        "url",
        "title",
        "company",
        "location",
        "salary_raw",
        "min_amount",
        "max_amount",
        "currency",
        "interval",
        "posted_at",
        "description_raw",
    )
    raw_records = [dict(zip(columns, row, strict=True)) for row in raw_rows]
    kept, duplicates_removed = deduplicate_jobs(raw_records, usd_to_idr=usd_to_idr)

    upsert_clean_jobs(conn, kept)

    kept_uids = {rec["job_uid"] for rec in kept}
    existing_clean_uids = {
        row[0] for row in conn.execute("SELECT job_uid FROM clean_jobs").fetchall()
    }
    superseded_uids = existing_clean_uids - kept_uids
    if superseded_uids:
        extracted_uids = {
            row[0] for row in conn.execute("SELECT job_uid FROM extracted_jobs").fetchall()
        }
        for uid in superseded_uids:
            if uid in extracted_uids:
                conn.execute(
                    "UPDATE clean_jobs SET is_duplicate = TRUE WHERE job_uid = ?",
                    [uid],
                )
            else:
                conn.execute("DELETE FROM clean_jobs WHERE job_uid = ?", [uid])

    non_swe_count = sum(1 for rec in kept if not rec.get("is_swe_relevant", True))
    stats = {
        "raw_count": len(raw_records),
        "kept_count": len(kept),
        "duplicates_removed": duplicates_removed,
    }
    logger.info(
        "Cleaned raw_jobs: raw={}, kept={}, duplicates_removed={}, non_swe={}",
        stats["raw_count"],
        stats["kept_count"],
        stats["duplicates_removed"],
        non_swe_count,
    )
    return stats
