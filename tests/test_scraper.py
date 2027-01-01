"""Tests for JobSpy dataframe mapping and resilient multi-query scraping."""

from datetime import date

import pandas as pd
import pytest


def test_default_query_matrix_matches_plan() -> None:
    """Default queries and sites should cover core Indonesian SWE roles and portals."""
    from loker_pulse.ingestion.queries import DEFAULT_QUERIES, DEFAULT_SITES

    assert DEFAULT_QUERIES == [
        "Software Engineer",
        "Full Stack Developer",
        "Backend Developer",
        "Frontend Developer",
        "Mobile Developer",
        "DevOps Engineer",
    ]
    assert DEFAULT_SITES == ["linkedin", "indeed", "seek"]


def test_dataframe_to_raw_records_handles_nans_and_computes_uid() -> None:
    """JobSpy DataFrame rows should map cleanly to raw_jobs dicts with deterministic UIDs."""
    from loker_pulse.db import compute_job_uid
    from loker_pulse.ingestion.scraper import dataframe_to_raw_records

    df = pd.DataFrame(
        [
            {
                "id": "li-999",
                "site": "linkedin",
                "job_url": "https://linkedin.com/jobs/view/999",
                "title": "Backend Engineer",
                "company": "PT Cakra Digital",
                "location": "Jakarta, Indonesia",
                "min_amount": float("nan"),
                "max_amount": float("nan"),
                "currency": None,
                "interval": None,
                "date_posted": date(2026, 12, 15),
                "description": "Build Go services.",
            },
            {
                "id": "seek-42",
                "site": "seek",
                "job_url": "https://jobstreet.co.id/job/42",
                "title": "Full Stack Developer",
                "company": "PT Sinar Tech",
                "location": "Bandung, Indonesia",
                "min_amount": 15_000_000.0,
                "max_amount": 22_000_000.0,
                "currency": "IDR",
                "interval": "monthly",
                "date_posted": "2026-12-14",
                "description": "TypeScript and React.",
            },
        ]
    )

    records = dataframe_to_raw_records(df, search_term="Backend Developer")
    assert len(records) == 2

    first, second = records
    assert first["job_uid"] == compute_job_uid("linkedin", "li-999", first["url"])
    assert first["min_amount"] is None
    assert first["max_amount"] is None
    assert first["salary_raw"] is None
    assert first["posted_at"] == date(2026, 12, 15)
    assert first["search_term"] == "Backend Developer"

    assert second["job_uid"] == compute_job_uid("seek", "seek-42", second["url"])
    assert second["min_amount"] == 15_000_000.0
    assert second["max_amount"] == 22_000_000.0
    assert second["salary_raw"] == "IDR 15000000 - 22000000 (monthly)"
    assert second["posted_at"] == date(2026, 12, 14)


def test_scrape_indonesia_jobs_upserts_and_continues_after_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scraper should persist valid results, jitter between queries, and survive site errors."""
    from loker_pulse.db import get_connection, init_db
    from loker_pulse.ingestion.scraper import scrape_indonesia_jobs

    calls: list[dict[str, object]] = []
    sleeps: list[float] = []
    monkeypatch.setattr("loker_pulse.ingestion.scraper.time.sleep", sleeps.append)

    def fake_scrape_jobs(**kwargs: object) -> pd.DataFrame:
        calls.append(dict(kwargs))
        if kwargs["search_term"] == "Broken Query":
            raise RuntimeError("Simulated portal timeout")
        return pd.DataFrame(
            [
                {
                    "id": "job-1",
                    "site": "indeed",
                    "job_url": "https://id.indeed.com/viewjob?jk=job-1",
                    "title": "DevOps Engineer",
                    "company": "PT Awan Nusantara",
                    "location": "Jakarta, Indonesia",
                    "min_amount": 18_000_000.0,
                    "max_amount": 25_000_000.0,
                    "currency": "IDR",
                    "interval": "monthly",
                    "date_posted": date(2026, 12, 16),
                    "description": "Kubernetes and Terraform.",
                }
            ]
        )

    with get_connection(":memory:") as conn:
        init_db(conn)
        summary = scrape_indonesia_jobs(
            conn=conn,
            queries=["Broken Query", "DevOps Engineer", "Backend Developer"],
            sites=["indeed"],
            results_per_query=25,
            hours_old=72,
            min_delay_sec=1.0,
            max_delay_sec=1.0,
            scrape_fn=fake_scrape_jobs,
            max_retries=1,
        )

        # Broken Query fails, remaining 2 queries return same job_uid => 1 inserted, 1 skipped
        assert summary["queries_run"] == 3
        assert summary["queries_failed"] == 1
        assert summary["fetched"] == 2
        assert summary["inserted"] == 1
        assert summary["skipped"] == 1
        assert len(sleeps) == 2
        assert all(delay == 1.0 for delay in sleeps)
        assert calls[1]["location"] == "Indonesia"
        assert calls[1]["country_indeed"] == "Indonesia"
        assert calls[1]["results_wanted"] == 25
        assert calls[1]["hours_old"] == 72
        assert calls[1]["linkedin_fetch_description"] is True
        assert conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0] == 1


def test_scrape_indonesia_jobs_supports_progress_and_cancellation() -> None:
    """Scraper should report query progress and stop cleanly when stop_event is set."""
    import threading

    from loker_pulse.db import get_connection, init_db
    from loker_pulse.ingestion.scraper import scrape_indonesia_jobs

    progress_events: list[tuple[int, int, str]] = []
    stop_event = threading.Event()
    calls: list[str] = []

    def fake_scrape_jobs(**kwargs: object) -> pd.DataFrame:
        term = str(kwargs["search_term"])
        calls.append(term)
        stop_event.set()
        return pd.DataFrame()

    with get_connection(":memory:") as conn:
        init_db(conn)
        summary = scrape_indonesia_jobs(
            conn=conn,
            queries=["Backend Developer", "Frontend Developer"],
            sites=["indeed"],
            min_delay_sec=5.0,
            max_delay_sec=5.0,
            scrape_fn=fake_scrape_jobs,
            max_retries=1,
            progress_callback=lambda done, total, msg: progress_events.append((done, total, msg)),
            stop_event=stop_event,
        )

    assert calls == ["Backend Developer"]
    assert summary["queries_run"] == 1
    assert progress_events[0][0] == 0
    assert progress_events[-1][0] == 1
    assert all(total == 2 for _, total, _ in progress_events)


def test_sanitize_http_url_blocks_non_http_schemes() -> None:
    """Only http/https URLs with a host should survive ingestion URL sanitization."""
    from loker_pulse.ingestion.scraper import dataframe_to_raw_records, sanitize_http_url

    assert sanitize_http_url("https://example.com/job/1") == "https://example.com/job/1"
    assert sanitize_http_url("http://example.com/job/2") == "http://example.com/job/2"
    assert sanitize_http_url("javascript:alert(1)") is None
    assert sanitize_http_url("data:text/html,<script>") is None
    assert sanitize_http_url("not-a-url") is None
    assert sanitize_http_url(None) is None

    df = pd.DataFrame(
        [
            {
                "id": "bad-url-1",
                "site": "indeed",
                "job_url": "javascript:alert(1)",
                "title": "Backend Engineer",
                "company": "Acme",
                "location": "Jakarta",
            }
        ]
    )
    recs = dataframe_to_raw_records(df, search_term="Backend")
    assert recs[0]["url"] is None


def test_scrape_retries_stop_immediately_when_cancelled() -> None:
    """stop_event should abort retry attempts and backoff immediately."""
    import threading

    from loker_pulse.db import get_connection, init_db
    from loker_pulse.ingestion.scraper import scrape_indonesia_jobs

    stop_event = threading.Event()
    attempts = {"count": 0}

    def failing_scrape(**kwargs: object) -> pd.DataFrame:
        attempts["count"] += 1
        stop_event.set()
        raise RuntimeError("transient error")

    with get_connection(":memory:") as conn:
        init_db(conn)
        summary = scrape_indonesia_jobs(
            conn=conn,
            queries=["Backend Developer"],
            sites=["indeed"],
            min_delay_sec=0.0,
            max_delay_sec=0.0,
            scrape_fn=failing_scrape,
            max_retries=5,
            stop_event=stop_event,
        )

    assert attempts["count"] == 1
    assert summary["queries_failed"] == 0
