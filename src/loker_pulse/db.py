"""DuckDB schema definitions, connection helpers, and idempotent upsert operations."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb

from loker_pulse.config import get_settings

RAW_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS raw_jobs (
    job_uid VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    source_job_id VARCHAR,
    search_term VARCHAR,
    url VARCHAR,
    title VARCHAR NOT NULL,
    company VARCHAR,
    location VARCHAR,
    salary_raw VARCHAR,
    min_amount DOUBLE,
    max_amount DOUBLE,
    currency VARCHAR,
    interval VARCHAR,
    posted_at DATE,
    description_raw VARCHAR,
    scraped_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CLEAN_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS clean_jobs (
    job_uid VARCHAR PRIMARY KEY,
    source VARCHAR,
    url VARCHAR,
    title VARCHAR,
    company_normalized VARCHAR,
    city_normalized VARCHAR,
    salary_min_idr_mo BIGINT,
    salary_max_idr_mo BIGINT,
    posted_at DATE,
    description_clean VARCHAR,
    is_duplicate BOOLEAN DEFAULT FALSE,
    is_swe_relevant BOOLEAN DEFAULT TRUE,
    cleaned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

EXTRACTED_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS extracted_jobs (
    job_uid VARCHAR PRIMARY KEY,
    role_category VARCHAR,
    seniority VARCHAR,
    min_years_exp INTEGER,
    work_mode VARCHAR,
    programming_languages VARCHAR[],
    frameworks_libraries VARCHAR[],
    databases VARCHAR[],
    cloud_devops_tools VARCHAR[],
    architecture_concepts VARCHAR[],
    ai_dev_tools VARCHAR[],
    soft_skills VARCHAR[],
    ats_keywords VARCHAR[],
    english_proficiency VARCHAR,
    degree_required BOOLEAN,
    llm_model VARCHAR,
    extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

_RAW_COLUMNS = (
    "job_uid",
    "source",
    "source_job_id",
    "search_term",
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

_CLEAN_COLUMNS = (
    "job_uid",
    "source",
    "url",
    "title",
    "company_normalized",
    "city_normalized",
    "salary_min_idr_mo",
    "salary_max_idr_mo",
    "posted_at",
    "description_clean",
    "is_duplicate",
    "is_swe_relevant",
)

_EXTRACTED_COLUMNS = (
    "job_uid",
    "role_category",
    "seniority",
    "min_years_exp",
    "work_mode",
    "programming_languages",
    "frameworks_libraries",
    "databases",
    "cloud_devops_tools",
    "architecture_concepts",
    "ai_dev_tools",
    "soft_skills",
    "ats_keywords",
    "english_proficiency",
    "degree_required",
    "llm_model",
)


def compute_job_uid(
    source: str,
    source_job_id: str | None = None,
    url: str | None = None,
    title: str = "",
    company: str = "",
) -> str:
    """Compute a deterministic SHA-256 job UID from source and platform identifier."""
    clean_source = source.strip().lower()
    if source_job_id is not None and str(source_job_id).strip():
        identity = f"{clean_source}:{str(source_job_id).strip()}"
    elif url is not None and str(url).strip():
        identity = f"{clean_source}:{str(url).strip()}"
    else:
        identity = f"{clean_source}:{title.strip().lower()}:{company.strip().lower()}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


@contextmanager
def get_connection(
    db_path: str | Path | None = None,
    *,
    read_only: bool = False,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield an open DuckDB connection and ensure it is closed cleanly."""
    target = get_settings().db_path if db_path is None else db_path
    target_str = str(target)
    if target_str != ":memory:" and not read_only:
        Path(target_str).parent.mkdir(parents=True, exist_ok=True)

    conn = duckdb.connect(database=target_str, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all LokerPulse tables if they do not already exist."""
    conn.execute(RAW_JOBS_DDL)
    conn.execute(CLEAN_JOBS_DDL)
    conn.execute(EXTRACTED_JOBS_DDL)
    conn.execute(
        "ALTER TABLE clean_jobs ADD COLUMN IF NOT EXISTS is_swe_relevant BOOLEAN DEFAULT TRUE"
    )


def init_db(
    target: str | Path | duckdb.DuckDBPyConnection | None = None,
) -> Path | None:
    """Initialize schema on an existing DuckDB connection or database file path."""
    if isinstance(target, duckdb.DuckDBPyConnection):
        init_schema(target)
        return None

    resolved_path = get_settings().db_path if target is None else Path(target)
    with get_connection(resolved_path) as conn:
        init_schema(conn)
    return resolved_path


def get_database_stats(conn: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Return table counts and latest activity timestamps for pipeline status views."""
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    }
    required = {"raw_jobs", "clean_jobs", "extracted_jobs"}
    if not required.issubset(tables):
        return {
            "initialized": False,
            "raw_count": 0,
            "clean_count": 0,
            "unique_clean_count": 0,
            "non_swe_count": 0,
            "extracted_count": 0,
            "pending_extraction_count": 0,
            "last_scraped_at": None,
            "last_cleaned_at": None,
            "last_extracted_at": None,
        }

    raw_count, last_scraped_at = conn.execute(
        "SELECT COUNT(*), MAX(scraped_at) FROM raw_jobs"
    ).fetchone()
    clean_count, unique_clean_count, non_swe_count, last_cleaned_at = conn.execute(
        """
        SELECT
            COUNT(*),
            COUNT(CASE WHEN COALESCE(is_duplicate, FALSE) = FALSE THEN 1 END),
            COUNT(CASE
                WHEN COALESCE(is_duplicate, FALSE) = FALSE
                 AND COALESCE(is_swe_relevant, TRUE) = FALSE
                THEN 1
            END),
            MAX(cleaned_at)
        FROM clean_jobs
        """
    ).fetchone()
    extracted_count, last_extracted_at = conn.execute(
        "SELECT COUNT(*), MAX(extracted_at) FROM extracted_jobs"
    ).fetchone()
    pending_extraction_count = conn.execute(
        """
        SELECT COUNT(*)
        FROM clean_jobs c
        WHERE COALESCE(c.is_duplicate, FALSE) = FALSE
          AND COALESCE(c.is_swe_relevant, TRUE) = TRUE
          AND c.description_clean IS NOT NULL
          AND TRIM(c.description_clean) != ''
          AND c.job_uid NOT IN (SELECT job_uid FROM extracted_jobs)
        """
    ).fetchone()[0]

    return {
        "initialized": True,
        "raw_count": int(raw_count or 0),
        "clean_count": int(clean_count or 0),
        "unique_clean_count": int(unique_clean_count or 0),
        "non_swe_count": int(non_swe_count or 0),
        "extracted_count": int(extracted_count or 0),
        "pending_extraction_count": int(pending_extraction_count or 0),
        "last_scraped_at": last_scraped_at,
        "last_cleaned_at": last_cleaned_at,
        "last_extracted_at": last_extracted_at,
    }


def _extract_rows(
    records: Sequence[Mapping[str, Any]],
    columns: tuple[str, ...],
    defaults: Mapping[str, Any] | None = None,
) -> list[tuple[Any, ...]]:
    """Map record dicts into ordered parameter tuples matching the given column list."""
    default_map = defaults or {}
    return [
        tuple(record.get(col, default_map.get(col)) for col in columns)
        for record in records
    ]


def _build_upsert_sql(
    table: str,
    columns: tuple[str, ...],
    *,
    conflict_action: str,
) -> str:
    col_list = ", ".join(columns)
    placeholders = ", ".join(["?"] * len(columns))
    return f"INSERT INTO {table} ({col_list}) VALUES ({placeholders}) {conflict_action}"


def upsert_raw_jobs(
    conn: duckdb.DuckDBPyConnection,
    records: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    """Insert raw job rows idempotently, skipping existing job_uids.

    Returns a tuple of ``(inserted_count, skipped_count)``.
    """
    if not records:
        return (0, 0)

    before_count = conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0]
    sql = _build_upsert_sql(
        "raw_jobs",
        _RAW_COLUMNS,
        conflict_action="ON CONFLICT (job_uid) DO NOTHING",
    )
    rows = _extract_rows(records, _RAW_COLUMNS)
    conn.executemany(sql, rows)
    after_count = conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0]

    inserted = after_count - before_count
    skipped = len(records) - inserted
    return (inserted, skipped)


def _upsert_updating_rows(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    columns: tuple[str, ...],
    timestamp_col: str,
    records: Sequence[Mapping[str, Any]],
    defaults: Mapping[str, Any] | None = None,
) -> int:
    """Insert or update records by ``job_uid``, refreshing ``timestamp_col`` on conflict."""
    if not records:
        return 0

    update_assignments = ", ".join(
        f"{col} = EXCLUDED.{col}" for col in columns if col != "job_uid"
    )
    sql = _build_upsert_sql(
        table,
        columns,
        conflict_action=(
            f"ON CONFLICT (job_uid) DO UPDATE SET {update_assignments}, "
            f"{timestamp_col} = now()::TIMESTAMP"
        ),
    )
    rows = _extract_rows(records, columns, defaults=defaults)
    conn.executemany(sql, rows)
    return len(records)


def upsert_clean_jobs(
    conn: duckdb.DuckDBPyConnection,
    records: Sequence[Mapping[str, Any]],
) -> int:
    """Insert or update deduplicated clean job records idempotently."""
    return _upsert_updating_rows(
        conn,
        "clean_jobs",
        _CLEAN_COLUMNS,
        "cleaned_at",
        records,
        defaults={"is_duplicate": False, "is_swe_relevant": True},
    )


def upsert_extracted_jobs(
    conn: duckdb.DuckDBPyConnection,
    records: Sequence[Mapping[str, Any]],
) -> int:
    """Insert or update LLM-extracted job attributes idempotently."""
    list_cols = (
        "programming_languages",
        "frameworks_libraries",
        "databases",
        "cloud_devops_tools",
        "architecture_concepts",
        "ai_dev_tools",
        "soft_skills",
        "ats_keywords",
    )
    defaults: dict[str, Any] = {col: [] for col in list_cols}
    defaults["degree_required"] = False
    return _upsert_updating_rows(
        conn,
        "extracted_jobs",
        _EXTRACTED_COLUMNS,
        "extracted_at",
        records,
        defaults=defaults,
    )
