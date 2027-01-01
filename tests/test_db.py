"""Tests for DuckDB schema initialization and idempotent upsert helpers."""

from datetime import date
from pathlib import Path

import duckdb


def test_init_db_creates_expected_tables_and_is_idempotent() -> None:
    """Calling init_db multiple times on :memory: should create all three tables cleanly."""
    from loker_pulse.db import get_connection, init_db

    with get_connection(":memory:") as conn:
        init_db(conn)
        init_db(conn)

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert {"raw_jobs", "clean_jobs", "extracted_jobs"}.issubset(tables)

        extracted_cols = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'extracted_jobs'"
            ).fetchall()
        }
        assert {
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
            "extracted_at",
        }.issubset(extracted_cols)


def test_init_db_creates_parent_directory_for_file_path(tmp_path: Path) -> None:
    """Initializing a file-backed DB should create missing parent directories."""
    from loker_pulse.db import init_db

    db_file = tmp_path / "nested" / "dir" / "loker.duckdb"
    init_db(db_file)
    assert db_file.exists()


def test_upsert_raw_jobs_is_idempotent() -> None:
    """Re-inserting raw jobs with identical job_uid should skip duplicates without error."""
    from loker_pulse.db import compute_job_uid, get_connection, init_db, upsert_raw_jobs

    uid1 = compute_job_uid("linkedin", "12345", "https://linkedin.com/jobs/view/12345")
    uid2 = compute_job_uid("indeed", "abcde", "https://id.indeed.com/viewjob?jk=abcde")
    assert uid1 == compute_job_uid("linkedin", "12345", "https://linkedin.com/jobs/view/other")
    assert uid1 != uid2

    records = [
        {
            "job_uid": uid1,
            "source": "linkedin",
            "source_job_id": "12345",
            "search_term": "Backend Developer",
            "url": "https://linkedin.com/jobs/view/12345",
            "title": "Backend Engineer",
            "company": "PT Teknologi Nusantara",
            "location": "Jakarta, Indonesia",
            "salary_raw": "Rp 15.000.000 - Rp 20.000.000",
            "min_amount": 15000000.0,
            "max_amount": 20000000.0,
            "currency": "IDR",
            "interval": "monthly",
            "posted_at": date(2026, 12, 1),
            "description_raw": "Looking for Go and PostgreSQL engineer.",
        },
        {
            "job_uid": uid2,
            "source": "indeed",
            "source_job_id": "abcde",
            "search_term": "Software Engineer",
            "url": "https://id.indeed.com/viewjob?jk=abcde",
            "title": "Software Engineer",
            "company": "PT Karya Digital",
            "location": "Bandung",
            "salary_raw": None,
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 2),
            "description_raw": "Python and FastAPI experience required.",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        inserted, skipped = upsert_raw_jobs(conn, records)
        assert (inserted, skipped) == (2, 0)

        inserted2, skipped2 = upsert_raw_jobs(conn, records)
        assert (inserted2, skipped2) == (0, 2)

        count = conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0]
        assert count == 2


def test_upsert_clean_and_extracted_jobs_idempotent() -> None:
    """Upserting clean_jobs and extracted_jobs twice should update cleanly without duplicates."""
    from loker_pulse.db import (
        get_connection,
        init_db,
        upsert_clean_jobs,
        upsert_extracted_jobs,
    )

    clean_record = {
        "job_uid": "uid-1",
        "source": "linkedin",
        "url": "https://example.com/1",
        "title": "Senior Backend Engineer",
        "company_normalized": "teknologi nusantara",
        "city_normalized": "Jakarta",
        "salary_min_idr_mo": 20_000_000,
        "salary_max_idr_mo": 30_000_000,
        "posted_at": date(2026, 12, 10),
        "description_clean": "Build microservices in Go and PostgreSQL.",
        "is_duplicate": False,
    }

    extracted_record = {
        "job_uid": "uid-1",
        "role_category": "Backend",
        "seniority": "Senior",
        "min_years_exp": 4,
        "work_mode": "Hybrid",
        "programming_languages": ["Go", "SQL"],
        "frameworks_libraries": ["Gin"],
        "databases": ["PostgreSQL", "Redis"],
        "cloud_devops_tools": ["Docker", "Kubernetes"],
        "architecture_concepts": ["Microservices"],
        "ai_dev_tools": ["GitHub Copilot"],
        "soft_skills": ["Communication", "Teamwork"],
        "ats_keywords": ["Go", "PostgreSQL", "Microservices", "Kubernetes"],
        "english_proficiency": "Plus",
        "degree_required": True,
        "llm_model": "gemini-2.5-flash",
    }

    with get_connection(":memory:") as conn:
        init_db(conn)
        assert upsert_clean_jobs(conn, [clean_record]) == 1
        updated_clean = dict(clean_record, salary_max_idr_mo=32_000_000)
        assert upsert_clean_jobs(conn, [updated_clean]) == 1

        row = conn.execute(
            "SELECT salary_max_idr_mo FROM clean_jobs WHERE job_uid = 'uid-1'"
        ).fetchone()
        assert row == (32_000_000,)
        assert conn.execute("SELECT COUNT(*) FROM clean_jobs").fetchone()[0] == 1

        assert upsert_extracted_jobs(conn, [extracted_record]) == 1
        updated_extracted = dict(extracted_record, seniority="Lead/Staff")
        assert upsert_extracted_jobs(conn, [updated_extracted]) == 1

        ext_row = conn.execute(
            "SELECT seniority, programming_languages FROM extracted_jobs WHERE job_uid = 'uid-1'"
        ).fetchone()
        assert ext_row[0] == "Lead/Staff"
        assert ext_row[1] == ["Go", "SQL"]
        assert conn.execute("SELECT COUNT(*) FROM extracted_jobs").fetchone()[0] == 1
        assert isinstance(conn, duckdb.DuckDBPyConnection)


def test_get_database_stats_handles_uninitialized_and_populated_db() -> None:
    """get_database_stats should report readiness, counts, pending count, and timestamps."""
    from loker_pulse.db import (
        get_connection,
        get_database_stats,
        init_db,
        upsert_clean_jobs,
        upsert_extracted_jobs,
        upsert_raw_jobs,
    )

    with get_connection(":memory:") as conn:
        empty_stats = get_database_stats(conn)
        assert empty_stats["initialized"] is False
        assert empty_stats["raw_count"] == 0
        assert empty_stats["pending_extraction_count"] == 0

        init_db(conn)
        init_stats = get_database_stats(conn)
        assert init_stats["initialized"] is True
        assert init_stats["raw_count"] == 0
        assert init_stats["last_scraped_at"] is None

        upsert_raw_jobs(
            conn,
            [
                {
                    "job_uid": "u1",
                    "source": "linkedin",
                    "title": "Backend Engineer",
                    "description_raw": "Go and PostgreSQL",
                },
                {
                    "job_uid": "u2",
                    "source": "indeed",
                    "title": "Frontend Engineer",
                    "description_raw": "React and TypeScript",
                },
                {
                    "job_uid": "u3",
                    "source": "seek",
                    "title": "Backend Engineer Duplicate",
                    "description_raw": "Go and PostgreSQL",
                },
            ],
        )
        upsert_clean_jobs(
            conn,
            [
                {
                    "job_uid": "u1",
                    "source": "linkedin",
                    "title": "Backend Engineer",
                    "company_normalized": "acme",
                    "city_normalized": "Jakarta",
                    "description_clean": "Go and PostgreSQL",
                    "is_duplicate": False,
                },
                {
                    "job_uid": "u2",
                    "source": "indeed",
                    "title": "Frontend Engineer",
                    "company_normalized": "beta",
                    "city_normalized": "Bandung",
                    "description_clean": "React and TypeScript",
                    "is_duplicate": False,
                },
                {
                    "job_uid": "u3",
                    "source": "seek",
                    "title": "Backend Engineer Duplicate",
                    "company_normalized": "acme",
                    "city_normalized": "Jakarta",
                    "description_clean": "Go and PostgreSQL",
                    "is_duplicate": True,
                },
            ],
        )
        upsert_extracted_jobs(
            conn,
            [
                {
                    "job_uid": "u1",
                    "role_category": "Backend",
                    "seniority": "Mid",
                    "work_mode": "Hybrid",
                    "english_proficiency": "Plus",
                }
            ],
        )

        stats = get_database_stats(conn)
        assert stats["initialized"] is True
        assert stats["raw_count"] == 3
        assert stats["clean_count"] == 3
        assert stats["unique_clean_count"] == 2
        assert stats["extracted_count"] == 1
        assert stats["pending_extraction_count"] == 1
        assert stats["last_scraped_at"] is not None
        assert stats["last_cleaned_at"] is not None
        assert stats["last_extracted_at"] is not None


def test_upsert_raw_jobs_backfills_missing_description_and_salary() -> None:
    """Re-ingesting an existing job_uid should backfill blank description/salary fields only."""
    from loker_pulse.db import get_connection, init_db, upsert_raw_jobs

    with get_connection(":memory:") as conn:
        init_db(conn)
        first = {
            "job_uid": "li-empty",
            "source": "linkedin",
            "source_job_id": "100",
            "search_term": "Backend Developer",
            "url": "https://linkedin.com/jobs/100",
            "title": "Backend Engineer",
            "company": "PT Nusantara",
            "location": "Jakarta",
            "salary_raw": None,
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": None,
            "description_raw": "",
        }
        inserted1, skipped1 = upsert_raw_jobs(conn, [first])
        assert (inserted1, skipped1) == (1, 0)

        enriched = dict(
            first,
            description_raw="Build Go and PostgreSQL APIs.",
            salary_raw="Rp 20.000.000 - Rp 30.000.000",
            min_amount=20_000_000.0,
            max_amount=30_000_000.0,
            currency="IDR",
            interval="monthly",
            posted_at=date(2026, 12, 20),
        )
        inserted2, skipped2 = upsert_raw_jobs(conn, [enriched])
        assert (inserted2, skipped2) == (0, 1)

        row = conn.execute(
            "SELECT description_raw, salary_raw, min_amount, max_amount, currency, "
            "interval, posted_at FROM raw_jobs WHERE job_uid = 'li-empty'"
        ).fetchone()
        assert row == (
            "Build Go and PostgreSQL APIs.",
            "Rp 20.000.000 - Rp 30.000.000",
            20_000_000.0,
            30_000_000.0,
            "IDR",
            "monthly",
            date(2026, 12, 20),
        )

        # Existing non-empty description must not be overwritten by shorter/different text.
        different = dict(first, description_raw="Should not overwrite existing text.")
        upsert_raw_jobs(conn, [different])
        desc_after = conn.execute(
            "SELECT description_raw FROM raw_jobs WHERE job_uid = 'li-empty'"
        ).fetchone()[0]
        assert desc_after == "Build Go and PostgreSQL APIs."


def test_extraction_state_tracks_failures_dead_letter_and_reset() -> None:
    """extraction_state should track retries, mark dead-letter, and support reset."""
    from loker_pulse.db import (
        clear_extraction_state,
        get_connection,
        get_database_stats,
        init_db,
        record_extraction_failure,
        reset_failed_extractions,
        upsert_clean_jobs,
    )

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(
            conn,
            [
                {
                    "job_uid": "f1",
                    "source": "indeed",
                    "title": "Backend Engineer",
                    "company_normalized": "acme",
                    "city_normalized": "Jakarta",
                    "description_clean": "Go role",
                    "is_duplicate": False,
                    "is_swe_relevant": True,
                }
            ],
        )

        status1, attempts1 = record_extraction_failure(
            conn, "f1", "ValidationError: bad JSON", max_attempts=2, prompt_version="v1"
        )
        assert (status1, attempts1) == ("failed", 1)
        stats1 = get_database_stats(conn)
        assert stats1["failed_extraction_count"] == 1
        assert stats1["dead_letter_count"] == 0
        assert stats1["pending_extraction_count"] == 1

        status2, attempts2 = record_extraction_failure(
            conn, "f1", "Safety block", max_attempts=2, prompt_version="v1"
        )
        assert (status2, attempts2) == ("dead_letter", 2)
        stats2 = get_database_stats(conn)
        assert stats2["failed_extraction_count"] == 0
        assert stats2["dead_letter_count"] == 1
        assert stats2["pending_extraction_count"] == 0

        reset_count = reset_failed_extractions(conn, include_dead_letter=True)
        assert reset_count == 1
        stats3 = get_database_stats(conn)
        assert stats3["failed_extraction_count"] == 0
        assert stats3["dead_letter_count"] == 0
        assert stats3["pending_extraction_count"] == 1

        record_extraction_failure(conn, "f1", "boom", max_attempts=2, prompt_version="v1")
        clear_extraction_state(conn, ["f1"])
        assert get_database_stats(conn)["failed_extraction_count"] == 0


def test_init_schema_migrates_legacy_tables() -> None:
    """init_schema should add new columns to pre-existing clean_jobs and extracted_jobs tables."""
    from loker_pulse.db import get_connection, init_schema

    with get_connection(":memory:") as conn:
        conn.execute(
            """
            CREATE TABLE clean_jobs (
                job_uid VARCHAR PRIMARY KEY,
                source VARCHAR,
                title VARCHAR,
                is_duplicate BOOLEAN DEFAULT FALSE
            );
            CREATE TABLE extracted_jobs (
                job_uid VARCHAR PRIMARY KEY,
                role_category VARCHAR
            );
            """
        )
        init_schema(conn)

        clean_cols = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'clean_jobs'"
            ).fetchall()
        }
        ext_cols = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'extracted_jobs'"
            ).fetchall()
        }
        assert "is_swe_relevant" in clean_cols
        assert "prompt_version" in ext_cols
        assert "content_hash" in ext_cols


def test_get_connection_retries_transient_lock_errors(monkeypatch, tmp_path: Path) -> None:
    """get_connection should retry brief DuckDB file-lock errors before succeeding."""
    import duckdb

    from loker_pulse.db import get_connection

    attempts = {"count": 0}
    real_connect = duckdb.connect
    db_file = tmp_path / "retry.duckdb"

    def flaky_connect(*args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise duckdb.IOException("Could not set lock on file: used by another process")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr("loker_pulse.db.duckdb.connect", flaky_connect)
    monkeypatch.setattr("loker_pulse.db.time.sleep", lambda _: None)

    with get_connection(db_file) as conn:
        assert conn.execute("SELECT 1").fetchone() == (1,)
    assert attempts["count"] == 2


def test_pipeline_runs_persists_and_lists_recent_history() -> None:
    """record_pipeline_run should persist summaries that survive across connections."""
    from datetime import UTC, datetime

    from loker_pulse.db import (
        get_connection,
        get_recent_pipeline_runs,
        init_db,
        record_pipeline_run,
    )

    with get_connection(":memory:") as conn:
        init_db(conn)
        started = datetime(2027, 1, 1, 10, 0, tzinfo=UTC)
        finished = datetime(2027, 1, 1, 10, 2, tzinfo=UTC)
        record_pipeline_run(
            conn,
            run_id="run-1",
            operation="clean",
            status="completed",
            started_at=started,
            finished_at=finished,
            summary={"raw_count": 50, "kept_count": 48},
            error=None,
        )
        df = get_recent_pipeline_runs(conn, limit=10)
        assert len(df) == 1
        assert df.iloc[0]["operation"] == "clean"
        assert df.iloc[0]["status"] == "completed"
        assert df.iloc[0]["duration_sec"] == 120.0
        assert "kept_count" in df.iloc[0]["summary_json"]
