"""DuckDB schema definitions, connection helpers, and idempotent upsert operations."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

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
    prompt_version VARCHAR,
    content_hash VARCHAR,
    extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

EXTRACTION_STATE_DDL = """
CREATE TABLE IF NOT EXISTS extraction_state (
    job_uid VARCHAR PRIMARY KEY,
    status VARCHAR NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error VARCHAR,
    prompt_version VARCHAR,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

PIPELINE_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id VARCHAR PRIMARY KEY,
    operation VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    duration_sec DOUBLE,
    summary_json VARCHAR,
    error VARCHAR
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
    "prompt_version",
    "content_hash",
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


def _is_lock_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "lock" in msg or "used by another process" in msg or "conflicting" in msg


@contextmanager
def get_connection(
    db_path: str | Path | None = None,
    *,
    read_only: bool = False,
    lock_retries: int = 3,
    lock_retry_delay_sec: float = 0.2,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield an open DuckDB connection, retrying brief file-lock conflicts."""
    target = get_settings().db_path if db_path is None else db_path
    target_str = str(target)
    if target_str != ":memory:" and not read_only:
        Path(target_str).parent.mkdir(parents=True, exist_ok=True)

    attempts = max(1, lock_retries)
    conn: duckdb.DuckDBPyConnection | None = None
    for attempt in range(attempts):
        try:
            conn = duckdb.connect(database=target_str, read_only=read_only)
            break
        except duckdb.IOException as exc:
            if target_str == ":memory:" or not _is_lock_error(exc):
                raise
            if attempt + 1 >= attempts:
                raise duckdb.IOException(
                    f"DuckDB database '{target_str}' is locked by another process "
                    "(for example, the CLI and web app running at the same time). "
                    f"Stop the other process and retry. Original error: {exc}"
                ) from exc
            time.sleep(lock_retry_delay_sec * (2**attempt))

    assert conn is not None
    try:
        yield conn
    finally:
        conn.close()


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all LokerPulse tables if they do not already exist."""
    conn.execute(RAW_JOBS_DDL)
    conn.execute(CLEAN_JOBS_DDL)
    conn.execute(EXTRACTED_JOBS_DDL)
    conn.execute(EXTRACTION_STATE_DDL)
    conn.execute(PIPELINE_RUNS_DDL)
    conn.execute(
        "ALTER TABLE clean_jobs ADD COLUMN IF NOT EXISTS is_swe_relevant BOOLEAN DEFAULT TRUE"
    )
    conn.execute("ALTER TABLE extracted_jobs ADD COLUMN IF NOT EXISTS prompt_version VARCHAR")
    conn.execute("ALTER TABLE extracted_jobs ADD COLUMN IF NOT EXISTS content_hash VARCHAR")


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
            "failed_extraction_count": 0,
            "dead_letter_count": 0,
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
    has_state_table = "extraction_state" in tables
    if has_state_table:
        failed_extraction_count, dead_letter_count = conn.execute(
            """
            SELECT
                COUNT(CASE WHEN status = 'failed' THEN 1 END),
                COUNT(CASE WHEN status = 'dead_letter' THEN 1 END)
            FROM extraction_state
            """
        ).fetchone()
        dead_letter_clause = (
            "AND c.job_uid NOT IN ("
            "SELECT job_uid FROM extraction_state WHERE status = 'dead_letter')"
        )
    else:
        failed_extraction_count, dead_letter_count = 0, 0
        dead_letter_clause = ""

    pending_extraction_count = conn.execute(
        f"""
        SELECT COUNT(*)
        FROM clean_jobs c
        WHERE COALESCE(c.is_duplicate, FALSE) = FALSE
          AND COALESCE(c.is_swe_relevant, TRUE) = TRUE
          AND c.description_clean IS NOT NULL
          AND TRIM(c.description_clean) != ''
          AND c.job_uid NOT IN (SELECT job_uid FROM extracted_jobs)
          {dead_letter_clause}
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
        "failed_extraction_count": int(failed_extraction_count or 0),
        "dead_letter_count": int(dead_letter_count or 0),
        "last_scraped_at": last_scraped_at,
        "last_cleaned_at": last_cleaned_at,
        "last_extracted_at": last_extracted_at,
    }


_RAW_COLUMN_TYPES: dict[str, str] = {
    "job_uid": "VARCHAR",
    "source": "VARCHAR",
    "source_job_id": "VARCHAR",
    "search_term": "VARCHAR",
    "url": "VARCHAR",
    "title": "VARCHAR",
    "company": "VARCHAR",
    "location": "VARCHAR",
    "salary_raw": "VARCHAR",
    "min_amount": "DOUBLE",
    "max_amount": "DOUBLE",
    "currency": "VARCHAR",
    "interval": "VARCHAR",
    "posted_at": "DATE",
    "description_raw": "VARCHAR",
}

_CLEAN_COLUMN_TYPES: dict[str, str] = {
    "job_uid": "VARCHAR",
    "source": "VARCHAR",
    "url": "VARCHAR",
    "title": "VARCHAR",
    "company_normalized": "VARCHAR",
    "city_normalized": "VARCHAR",
    "salary_min_idr_mo": "BIGINT",
    "salary_max_idr_mo": "BIGINT",
    "posted_at": "DATE",
    "description_clean": "VARCHAR",
    "is_duplicate": "BOOLEAN",
    "is_swe_relevant": "BOOLEAN",
}

_EXTRACTED_COLUMN_TYPES: dict[str, str] = {
    "job_uid": "VARCHAR",
    "role_category": "VARCHAR",
    "seniority": "VARCHAR",
    "min_years_exp": "INTEGER",
    "work_mode": "VARCHAR",
    "programming_languages": "VARCHAR[]",
    "frameworks_libraries": "VARCHAR[]",
    "databases": "VARCHAR[]",
    "cloud_devops_tools": "VARCHAR[]",
    "architecture_concepts": "VARCHAR[]",
    "ai_dev_tools": "VARCHAR[]",
    "soft_skills": "VARCHAR[]",
    "ats_keywords": "VARCHAR[]",
    "english_proficiency": "VARCHAR",
    "degree_required": "BOOLEAN",
    "llm_model": "VARCHAR",
    "prompt_version": "VARCHAR",
    "content_hash": "VARCHAR",
}


def _bulk_insert_with_conflict(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    columns: tuple[str, ...],
    column_types: Mapping[str, str],
    records: Sequence[Mapping[str, Any]],
    *,
    conflict_action: str,
    defaults: Mapping[str, Any] | None = None,
) -> None:
    """Register records as a temporary DataFrame view and bulk-upsert into DuckDB."""
    default_map = defaults or {}
    payload = {
        col: [record.get(col, default_map.get(col)) for record in records]
        for col in columns
    }
    df = pd.DataFrame(payload)
    view_name = f"_loker_bulk_{table}"
    col_list = ", ".join(columns)
    select_exprs = ", ".join(
        f'CAST("{col}" AS {column_types[col]}) AS "{col}"' for col in columns
    )
    cur = conn.cursor()
    try:
        cur.register(view_name, df)
        try:
            cur.execute(
                f"INSERT INTO {table} ({col_list}) "
                f"SELECT {select_exprs} FROM {view_name} "
                f"{conflict_action}"
            )
        finally:
            cur.unregister(view_name)
    finally:
        cur.close()


def upsert_raw_jobs(
    conn: duckdb.DuckDBPyConnection,
    records: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    """Insert raw job rows idempotently, backfilling blank fields on existing job_uids.

    Returns a tuple of ``(inserted_count, skipped_count)``.
    """
    if not records:
        return (0, 0)

    before_count = conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0]
    conflict_action = """
        ON CONFLICT (job_uid) DO UPDATE SET
            company = COALESCE(NULLIF(TRIM(raw_jobs.company), ''), EXCLUDED.company),
            location = COALESCE(NULLIF(TRIM(raw_jobs.location), ''), EXCLUDED.location),
            salary_raw = COALESCE(NULLIF(TRIM(raw_jobs.salary_raw), ''), EXCLUDED.salary_raw),
            min_amount = COALESCE(raw_jobs.min_amount, EXCLUDED.min_amount),
            max_amount = COALESCE(raw_jobs.max_amount, EXCLUDED.max_amount),
            currency = COALESCE(NULLIF(TRIM(raw_jobs.currency), ''), EXCLUDED.currency),
            interval = COALESCE(NULLIF(TRIM(raw_jobs.interval), ''), EXCLUDED.interval),
            posted_at = COALESCE(raw_jobs.posted_at, EXCLUDED.posted_at),
            description_raw = COALESCE(
                NULLIF(TRIM(raw_jobs.description_raw), ''),
                EXCLUDED.description_raw
            )
        WHERE
            (NULLIF(TRIM(raw_jobs.description_raw), '') IS NULL
                AND NULLIF(TRIM(EXCLUDED.description_raw), '') IS NOT NULL)
            OR (NULLIF(TRIM(raw_jobs.salary_raw), '') IS NULL
                AND NULLIF(TRIM(EXCLUDED.salary_raw), '') IS NOT NULL)
            OR (raw_jobs.min_amount IS NULL AND EXCLUDED.min_amount IS NOT NULL)
            OR (raw_jobs.max_amount IS NULL AND EXCLUDED.max_amount IS NOT NULL)
            OR (NULLIF(TRIM(raw_jobs.currency), '') IS NULL
                AND NULLIF(TRIM(EXCLUDED.currency), '') IS NOT NULL)
            OR (NULLIF(TRIM(raw_jobs.interval), '') IS NULL
                AND NULLIF(TRIM(EXCLUDED.interval), '') IS NOT NULL)
            OR (raw_jobs.posted_at IS NULL AND EXCLUDED.posted_at IS NOT NULL)
            OR (NULLIF(TRIM(raw_jobs.company), '') IS NULL
                AND NULLIF(TRIM(EXCLUDED.company), '') IS NOT NULL)
            OR (NULLIF(TRIM(raw_jobs.location), '') IS NULL
                AND NULLIF(TRIM(EXCLUDED.location), '') IS NOT NULL)
    """
    _bulk_insert_with_conflict(
        conn,
        "raw_jobs",
        _RAW_COLUMNS,
        _RAW_COLUMN_TYPES,
        records,
        conflict_action=conflict_action,
    )
    after_count = conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0]

    inserted = after_count - before_count
    skipped = len(records) - inserted
    return (inserted, skipped)


def _upsert_updating_rows(
    conn: duckdb.DuckDBPyConnection,
    table: str,
    columns: tuple[str, ...],
    column_types: Mapping[str, str],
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
    conflict_action = (
        f"ON CONFLICT (job_uid) DO UPDATE SET {update_assignments}, "
        f"{timestamp_col} = now()::TIMESTAMP"
    )
    _bulk_insert_with_conflict(
        conn,
        table,
        columns,
        column_types,
        records,
        conflict_action=conflict_action,
        defaults=defaults,
    )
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
        _CLEAN_COLUMN_TYPES,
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
        _EXTRACTED_COLUMN_TYPES,
        "extracted_at",
        records,
        defaults=defaults,
    )


def record_extraction_failure(
    conn: duckdb.DuckDBPyConnection,
    job_uid: str,
    error_message: str,
    *,
    max_attempts: int = 3,
    prompt_version: str | None = None,
) -> tuple[str, int]:
    """Increment failure attempts for a job_uid and transition to dead_letter past max_attempts."""
    existing = conn.execute(
        "SELECT attempts FROM extraction_state WHERE job_uid = ?",
        [job_uid],
    ).fetchone()
    attempts = int(existing[0]) + 1 if existing else 1
    status = "dead_letter" if attempts >= max(1, max_attempts) else "failed"
    truncated_error = error_message.strip()[:1000]
    conn.execute(
        """
        INSERT INTO extraction_state (
            job_uid, status, attempts, last_error, prompt_version, updated_at
        )
        VALUES (?, ?, ?, ?, ?, now()::TIMESTAMP)
        ON CONFLICT (job_uid) DO UPDATE SET
            status = EXCLUDED.status,
            attempts = EXCLUDED.attempts,
            last_error = EXCLUDED.last_error,
            prompt_version = EXCLUDED.prompt_version,
            updated_at = now()::TIMESTAMP
        """,
        [job_uid, status, attempts, truncated_error, prompt_version],
    )
    return (status, attempts)


def clear_extraction_state(
    conn: duckdb.DuckDBPyConnection,
    job_uids: Sequence[str],
) -> None:
    """Remove extraction failure records for successfully extracted job_uids."""
    if not job_uids:
        return
    placeholders = ", ".join(["?"] * len(job_uids))
    conn.execute(
        f"DELETE FROM extraction_state WHERE job_uid IN ({placeholders})",
        list(job_uids),
    )


def reset_failed_extractions(
    conn: duckdb.DuckDBPyConnection,
    *,
    include_dead_letter: bool = True,
) -> int:
    """Clear failed (and optionally dead-letter) extraction state rows so they can be retried."""
    statuses = ("failed", "dead_letter") if include_dead_letter else ("failed",)
    placeholders = ", ".join(["?"] * len(statuses))
    count = conn.execute(
        f"SELECT COUNT(*) FROM extraction_state WHERE status IN ({placeholders})",
        list(statuses),
    ).fetchone()[0]
    if count:
        conn.execute(
            f"DELETE FROM extraction_state WHERE status IN ({placeholders})",
            list(statuses),
        )
    return int(count or 0)


def record_pipeline_run(
    conn: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    operation: str,
    status: str,
    started_at: datetime | None,
    finished_at: datetime | None,
    summary: Mapping[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """Persist a completed, cancelled, or failed pipeline run summary to DuckDB."""
    duration_sec: float | None = None
    if started_at is not None and finished_at is not None:
        duration_sec = max(0.0, (finished_at - started_at).total_seconds())
    summary_json = json.dumps(dict(summary or {}), ensure_ascii=False, default=str)
    conn.execute(
        """
        INSERT INTO pipeline_runs (
            run_id, operation, status, started_at, finished_at, duration_sec, summary_json, error
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (run_id) DO UPDATE SET
            status = EXCLUDED.status,
            finished_at = EXCLUDED.finished_at,
            duration_sec = EXCLUDED.duration_sec,
            summary_json = EXCLUDED.summary_json,
            error = EXCLUDED.error
        """,
        [
            run_id,
            operation,
            status,
            started_at.replace(tzinfo=None) if started_at else None,
            finished_at.replace(tzinfo=None) if finished_at else None,
            duration_sec,
            summary_json,
            error[:1000] if error else None,
        ],
    )


def get_recent_pipeline_runs(
    conn: duckdb.DuckDBPyConnection,
    *,
    limit: int = 20,
) -> pd.DataFrame:
    """Return recent persisted pipeline runs ordered newest first."""
    return conn.execute(
        """
        SELECT run_id, operation, status, started_at, finished_at, duration_sec, summary_json, error
        FROM pipeline_runs
        ORDER BY started_at DESC NULLS LAST, run_id DESC
        LIMIT ?
        """,
        [max(1, limit)],
    ).df()
