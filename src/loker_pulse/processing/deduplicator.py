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

_COUNTRY_PROTECTED_PREFIXES = frozenset(
    {
        "bank",
        "pos",
        "garuda",
        "pertamina",
        "kereta",
        "pelabuhan",
        "pln",
        "asuransi",
        "semen",
    }
)

_GENERIC_TITLES = frozenset(
    {
        "software engineer",
        "software developer",
        "backend engineer",
        "backend developer",
        "back end engineer",
        "back end developer",
        "frontend engineer",
        "frontend developer",
        "front end engineer",
        "front end developer",
        "full stack engineer",
        "full stack developer",
        "fullstack engineer",
        "fullstack developer",
        "mobile engineer",
        "mobile developer",
        "devops engineer",
        "data engineer",
        "qa engineer",
        "developer",
        "programmer",
        "web developer",
    }
)

_CITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:jakarta|dki\s+jakarta)\b", re.IGNORECASE), "Jakarta"),
    (re.compile(r"\b(?:tangerang|bsd)\b", re.IGNORECASE), "Tangerang"),
    (re.compile(r"\bbekasi\b", re.IGNORECASE), "Bekasi"),
    (re.compile(r"\bcikarang\b", re.IGNORECASE), "Cikarang"),
    (re.compile(r"\bkarawang\b", re.IGNORECASE), "Karawang"),
    (re.compile(r"\bpurwakarta\b", re.IGNORECASE), "Purwakarta"),
    (re.compile(r"\bdepok\b", re.IGNORECASE), "Depok"),
    (re.compile(r"\bbogor\b", re.IGNORECASE), "Bogor"),
    (re.compile(r"\bbandung|sumedang\b", re.IGNORECASE), "Bandung"),
    (re.compile(r"\bsurabaya\b", re.IGNORECASE), "Surabaya"),
    (re.compile(r"\bsidoarjo\b", re.IGNORECASE), "Sidoarjo"),
    (re.compile(r"\b(?:yogyakarta|jogja|sleman|bantul)\b", re.IGNORECASE), "Yogyakarta"),
    (re.compile(r"\b(?:bali|denpasar|badung|ubud|canggu|gianyar)\b", re.IGNORECASE), "Bali"),
    (re.compile(r"\b(?:semarang|surakarta|solo)\b", re.IGNORECASE), "Semarang"),
    (re.compile(r"\bmedan\b", re.IGNORECASE), "Medan"),
    (re.compile(r"\bbatam\b", re.IGNORECASE), "Batam"),
    (re.compile(r"\bbintan\b", re.IGNORECASE), "Bintan"),
    (re.compile(r"\bmalang\b", re.IGNORECASE), "Malang"),
    (re.compile(r"\bmakassar\b", re.IGNORECASE), "Makassar"),
    (re.compile(r"\bbalikpapan\b", re.IGNORECASE), "Balikpapan"),
    (re.compile(r"\bpalembang\b", re.IGNORECASE), "Palembang"),
    (re.compile(r"\bpekanbaru\b", re.IGNORECASE), "Pekanbaru"),
    (re.compile(r"\b(?:remote|wfh|work\s+from\s+home)\b", re.IGNORECASE), "Remote"),
)

_COUNTRY_ONLY_RE = re.compile(
    r"^\s*(?:(?:jw|west\s+java|central\s+java|east\s+java|jawa\s+\w+|banten|java|"
    r"sumatra|kalimantan|sulawesi|riau|papua)\s*,\s*)?indonesia\s*$",
    re.IGNORECASE,
)

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_BREAK_RE = re.compile(r"<(?:/?(?:p|div|li|br|tr|h[1-6]|ul|ol)\b[^>]*)/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_PUNCT_RE = re.compile(r"[^\w\s]")
_INLINE_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NL_RE = re.compile(r"\n{2,}")


def normalize_company_name(company: str | None) -> str:
    """Normalize a company name while preserving identity words like 'Bank Indonesia'."""
    if not company:
        return ""
    cleaned = _PUNCT_RE.sub(" ", company.lower())
    raw_tokens = cleaned.split()
    tokens_no_ind = [tok for tok in raw_tokens if tok not in _COMPANY_STOP_WORDS]
    if (
        "indonesia" in raw_tokens
        and len(tokens_no_ind) == 1
        and tokens_no_ind[0] in _COUNTRY_PROTECTED_PREFIXES
    ):
        # Preserve "indonesia" in national institution names such as "Bank Indonesia".
        stop_without_country = _COMPANY_STOP_WORDS - {"indonesia"}
        return " ".join(tok for tok in raw_tokens if tok not in stop_without_country)
    if not tokens_no_ind:
        return " ".join(raw_tokens).strip()
    return " ".join(tokens_no_ind)


def normalize_city(location: str | None) -> str:
    """Map raw location strings to standardized cities, separating Remote vs Unspecified."""
    if not location or not location.strip():
        return "Other"
    for pattern, canonical_city in _CITY_PATTERNS:
        if pattern.search(location):
            return canonical_city
    if _COUNTRY_ONLY_RE.match(location):
        return "Indonesia (Unspecified)"
    return "Other"


def clean_text(text: str | None) -> str:
    """Drop script/style blocks and HTML tags while preserving paragraph/bullet breaks."""
    if not text:
        return ""
    unescaped = html.unescape(text)
    without_comments = _HTML_COMMENT_RE.sub(" ", unescaped)
    without_blocks = _SCRIPT_STYLE_RE.sub(" ", without_comments)
    with_breaks = _HTML_BREAK_RE.sub("\n", without_blocks)
    without_tags = _HTML_TAG_RE.sub(" ", with_breaks)
    lines = [_INLINE_WS_RE.sub(" ", line).strip() for line in without_tags.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return _MULTI_NL_RE.sub("\n", joined).strip()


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

    # Pass 1: exact match on (company_normalized, title_lower, city_normalized).
    # For generic titles like "Software Engineer", require description similarity before merging.
    seen_exact: dict[tuple[str, ...], list[str]] = defaultdict(list)
    pass1_kept: list[dict[str, Any]] = []
    duplicates_removed = 0

    for cand in candidates:
        title_lower = cand["title"].lower()
        company_norm = cand["company_normalized"]
        city_norm = cand["city_normalized"]
        desc_prefix = cand["description_clean"][:300].lower()
        if company_norm:
            key: tuple[str, ...] = (company_norm, title_lower, city_norm)
        else:
            key = ("", title_lower, city_norm, desc_prefix[:200])

        existing_prefixes = seen_exact.get(key)
        is_exact_dup = False
        if existing_prefixes is not None:
            if company_norm and title_lower in _GENERIC_TITLES and len(desc_prefix) >= 80:
                is_exact_dup = any(
                    len(ep) < 80 or fuzz.token_sort_ratio(desc_prefix, ep) >= 70
                    for ep in existing_prefixes
                )
            else:
                is_exact_dup = True

        if is_exact_dup:
            duplicates_removed += 1
            continue
        seen_exact[key].append(desc_prefix)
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
    superseded_uids = sorted(existing_clean_uids - kept_uids)
    if superseded_uids:
        placeholders = ", ".join(["?"] * len(superseded_uids))
        conn.execute(
            f"""
            UPDATE clean_jobs
            SET is_duplicate = TRUE
            WHERE job_uid IN ({placeholders})
              AND job_uid IN (SELECT job_uid FROM extracted_jobs)
            """,
            superseded_uids,
        )
        conn.execute(
            f"""
            DELETE FROM clean_jobs
            WHERE job_uid IN ({placeholders})
              AND job_uid NOT IN (SELECT job_uid FROM extracted_jobs)
            """,
            superseded_uids,
        )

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
