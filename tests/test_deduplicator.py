"""Tests for company/city normalization and exact/fuzzy job deduplication."""

from datetime import date

import pytest


@pytest.mark.parametrize(
    ("raw_company", "expected"),
    [
        ("PT Teknologi Nusantara Tbk", "teknologi nusantara"),
        ("PT. Bank Digital Indonesia (Persero) Tbk.", "bank digital"),
        ("Bank Indonesia", "bank indonesia"),
        ("GoTo Financial Pte. Ltd.", "goto financial"),
        ("Shopee Indonesia", "shopee"),
        ("CV Karya Mandiri", "karya mandiri"),
        ("Acme Software, Inc.", "acme software"),
        (None, ""),
    ],
)
def test_normalize_company_name(raw_company: str | None, expected: str) -> None:
    """Indonesian and corporate entity suffixes/prefixes should be stripped cleanly."""
    from loker_pulse.processing.deduplicator import normalize_company_name

    assert normalize_company_name(raw_company) == expected


@pytest.mark.parametrize(
    ("raw_location", "expected"),
    [
        ("Jakarta Selatan, DKI Jakarta", "Jakarta"),
        ("South Jakarta, Indonesia", "Jakarta"),
        ("Kota Bandung, Jawa Barat", "Bandung"),
        ("Surabaya, East Java", "Surabaya"),
        ("Sleman, DI Yogyakarta", "Yogyakarta"),
        ("Denpasar, Bali", "Bali"),
        ("Remote, Indonesia", "Remote"),
        ("Cikarang Pusat, West Java, Indonesia", "Cikarang"),
        ("Purwakarta, JW, Indonesia", "Purwakarta"),
        ("Bintan Island, Indonesia", "Bintan"),
        ("Sidoarjo, East Java, Indonesia", "Sidoarjo"),
        ("Indonesia", "Indonesia (Unspecified)"),
        ("JW, Indonesia", "Indonesia (Unspecified)"),
        ("Bangkok, JW, Indonesia", "Other"),
        (None, "Other"),
    ],
)
def test_normalize_city(raw_location: str | None, expected: str) -> None:
    """Location variants should map to standardized Indonesian city labels."""
    from loker_pulse.processing.deduplicator import normalize_city

    assert normalize_city(raw_location) == expected


def test_deduplicate_exact_match_prefers_richest_record() -> None:
    """Exact duplicates across portals should keep the record with salary and longer description."""
    from loker_pulse.processing.deduplicator import deduplicate_jobs

    raw_jobs = [
        {
            "job_uid": "uid-linkedin",
            "source": "linkedin",
            "url": "https://linkedin.com/jobs/1",
            "title": "Backend Engineer",
            "company": "PT Nusantara Tech Indonesia",
            "location": "South Jakarta",
            "salary_raw": None,
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 1),
            "description_raw": "Short description.",
        },
        {
            "job_uid": "uid-indeed",
            "source": "indeed",
            "url": "https://id.indeed.com/jobs/1",
            "title": "Backend Engineer",
            "company": "Nusantara Tech",
            "location": "Jakarta Selatan, DKI Jakarta",
            "salary_raw": "Rp 15.000.000 - Rp 22.000.000",
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 1),
            "description_raw": "Short description with full details about Go and PostgreSQL.",
        },
    ]

    kept, duplicate_count = deduplicate_jobs(raw_jobs, usd_to_idr=16200.0)
    assert duplicate_count == 1
    assert len(kept) == 1
    assert kept[0]["job_uid"] == "uid-indeed"
    assert kept[0]["salary_min_idr_mo"] == 15_000_000
    assert kept[0]["salary_max_idr_mo"] == 22_000_000
    assert kept[0]["company_normalized"] == "nusantara tech"
    assert kept[0]["city_normalized"] == "Jakarta"


def test_deduplicate_fuzzy_match_uses_title_and_description_prefix() -> None:
    """Fuzzy duplicates within same company should merge when title >= 90% and desc >= 85%."""
    from loker_pulse.processing.deduplicator import deduplicate_jobs

    shared_desc = (
        "We are looking for a skilled Full Stack Engineer proficient in TypeScript, "
        "React, Node.js, and PostgreSQL to build scalable fintech microservices in Jakarta. "
        "You will collaborate with product teams and deploy on AWS Kubernetes clusters."
    )
    raw_jobs = [
        {
            "job_uid": "uid-1",
            "source": "linkedin",
            "url": "https://linkedin.com/jobs/10",
            "title": "Senior Full Stack Engineer",
            "company": "PT Dompet Maju Tbk",
            "location": "Jakarta",
            "salary_raw": None,
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 5),
            "description_raw": shared_desc,
        },
        {
            "job_uid": "uid-2",
            "source": "seek",
            "url": "https://jobstreet.co.id/job/10",
            "title": "Full Stack Engineer, Senior",
            "company": "Dompet Maju",
            "location": "Remote",
            "salary_raw": "Rp 25.000.000 - Rp 35.000.000",
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 5),
            "description_raw": shared_desc + " Competitive benefits included.",
        },
        {
            "job_uid": "uid-3",
            "source": "seek",
            "url": "https://jobstreet.co.id/job/11",
            "title": "QA Automation Engineer",
            "company": "Dompet Maju",
            "location": "Jakarta",
            "salary_raw": None,
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 5),
            "description_raw": "Write automated Playwright and Pytest suites for mobile and web.",
        },
    ]

    kept, duplicate_count = deduplicate_jobs(raw_jobs)
    assert duplicate_count == 1
    assert len(kept) == 2
    kept_uids = {item["job_uid"] for item in kept}
    assert kept_uids == {"uid-2", "uid-3"}


def test_run_clean_pipeline_writes_clean_jobs_to_duckdb() -> None:
    """run_clean_pipeline should process raw_jobs into clean_jobs idempotently."""
    from loker_pulse.db import get_connection, init_db, upsert_raw_jobs
    from loker_pulse.processing.deduplicator import run_clean_pipeline

    raw_rows = [
        {
            "job_uid": "a1",
            "source": "linkedin",
            "source_job_id": "1",
            "search_term": "Backend Developer",
            "url": "https://example.com/a1",
            "title": "Backend Developer",
            "company": "PT Amanah Digital",
            "location": "DKI Jakarta",
            "salary_raw": "12 - 16 jt",
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 10),
            "description_raw": "<p>Go &amp; PostgreSQL backend developer.</p>",
        },
        {
            "job_uid": "a2",
            "source": "indeed",
            "source_job_id": "2",
            "search_term": "Backend Developer",
            "url": "https://example.com/a2",
            "title": "Backend Developer",
            "company": "Amanah Digital Indonesia",
            "location": "Jakarta Selatan",
            "salary_raw": None,
            "min_amount": None,
            "max_amount": None,
            "currency": None,
            "interval": None,
            "posted_at": date(2026, 12, 10),
            "description_raw": "Go & PostgreSQL.",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_raw_jobs(conn, raw_rows)

        stats = run_clean_pipeline(conn, usd_to_idr=16200.0)
        assert stats == {"raw_count": 2, "kept_count": 1, "duplicates_removed": 1}

        rows = conn.execute(
            "SELECT job_uid, salary_min_idr_mo, description_clean FROM clean_jobs"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "a1"
        assert rows[0][1] == 12_000_000
        assert rows[0][2] == "Go & PostgreSQL backend developer."


def test_run_clean_pipeline_flags_non_swe_roles() -> None:
    """Cleaning should preserve non-SWE listings while flagging is_swe_relevant=False."""
    from loker_pulse.db import get_connection, init_db, upsert_raw_jobs
    from loker_pulse.processing.deduplicator import run_clean_pipeline

    raw_rows = [
        {
            "job_uid": "swe-1",
            "source": "indeed",
            "source_job_id": "swe-1",
            "search_term": "Software Engineer",
            "url": "https://example.com/swe-1",
            "title": "Backend Engineer",
            "company": "PT Digital Nusantara",
            "location": "Jakarta",
            "posted_at": date(2026, 12, 10),
            "description_raw": "Go and PostgreSQL backend services.",
        },
        {
            "job_uid": "non-swe-1",
            "source": "indeed",
            "source_job_id": "non-swe-1",
            "search_term": "Software Engineer",
            "url": "https://example.com/non-swe-1",
            "title": "Mechanical Design Engineer",
            "company": "PT Mesin Jaya",
            "location": "Cikarang",
            "posted_at": date(2026, 12, 10),
            "description_raw": "CAD and piping layouts.",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_raw_jobs(conn, raw_rows)
        stats = run_clean_pipeline(conn)
        assert stats["kept_count"] == 2

        flags = dict(
            conn.execute("SELECT job_uid, is_swe_relevant FROM clean_jobs").fetchall()
        )
        assert flags == {"swe-1": True, "non-swe-1": False}


def test_clean_text_strips_script_style_and_preserves_bullets() -> None:
    """clean_text should drop script/style contents and preserve line breaks for lists."""
    from loker_pulse.processing.deduplicator import clean_text

    raw_html = (
        "<style>.x { color: red; }</style>"
        "<script>alert('xss')</script>"
        "<p>Requirements:</p><ul><li>Go &amp; SQL</li><li>Docker</li></ul>"
    )
    cleaned = clean_text(raw_html)
    assert "alert" not in cleaned
    assert "color: red" not in cleaned
    assert "Requirements:" in cleaned
    assert "Go & SQL" in cleaned
    assert "Docker" in cleaned
    assert "\n" in cleaned


def test_deduplicate_keeps_distinct_generic_title_roles_at_same_company() -> None:
    """Two postings sharing a generic title like Software Engineer with different text stay."""
    from loker_pulse.processing.deduplicator import deduplicate_jobs

    raw_jobs = [
        {
            "job_uid": "sw-1",
            "source": "linkedin",
            "url": "https://example.com/sw1",
            "title": "Software Engineer",
            "company": "PT Nusantara Tech",
            "location": "Jakarta",
            "posted_at": date(2026, 12, 10),
            "description_raw": (
                "Build distributed Go microservices on Kubernetes with PostgreSQL, Redis, "
                "and gRPC for our high-throughput payment clearing engine."
            ),
        },
        {
            "job_uid": "sw-2",
            "source": "indeed",
            "url": "https://example.com/sw2",
            "title": "Software Engineer",
            "company": "Nusantara Tech",
            "location": "Jakarta",
            "posted_at": date(2026, 12, 11),
            "description_raw": (
                "Craft accessible design systems and mobile-first dashboards using React, "
                "TypeScript, Next.js, Tailwind CSS, and Playwright end-to-end testing."
            ),
        },
    ]

    kept, dups = deduplicate_jobs(raw_jobs)
    assert len(kept) == 2
    assert dups == 0
