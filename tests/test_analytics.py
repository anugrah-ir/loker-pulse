"""Tests for DuckDB analytical queries and filter behavior."""

from datetime import date

import pytest


@pytest.fixture
def populated_analytics_conn():
    """Create an in-memory DuckDB populated with clean and extracted jobs."""
    from loker_pulse.db import (
        get_connection,
        init_db,
        upsert_clean_jobs,
        upsert_extracted_jobs,
    )

    clean_rows = [
        {
            "job_uid": "j1",
            "source": "linkedin",
            "url": "https://example.com/j1",
            "title": "Senior Backend Engineer (Go)",
            "company_normalized": "fintech nusantara",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 20_000_000,
            "salary_max_idr_mo": 30_000_000,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Go PostgreSQL Kubernetes microservices.",
            "is_duplicate": False,
        },
        {
            "job_uid": "j2",
            "source": "indeed",
            "url": "https://example.com/j2",
            "title": "Backend Developer",
            "company_normalized": "cloud jaya",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 12_000_000,
            "salary_max_idr_mo": 18_000_000,
            "posted_at": date(2026, 12, 11),
            "description_clean": "Go PostgreSQL Docker REST API.",
            "is_duplicate": False,
        },
        {
            "job_uid": "j3",
            "source": "seek",
            "url": "https://example.com/j3",
            "title": "Full Stack Engineer",
            "company_normalized": "commerce id",
            "city_normalized": "Bandung",
            "salary_min_idr_mo": 10_000_000,
            "salary_max_idr_mo": 14_000_000,
            "posted_at": date(2026, 12, 12),
            "description_clean": "TypeScript React Node.js PostgreSQL.",
            "is_duplicate": False,
        },
        {
            "job_uid": "j4",
            "source": "linkedin",
            "url": "https://example.com/j4",
            "title": "Frontend Engineer",
            "company_normalized": "startup bali",
            "city_normalized": "Remote",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 13),
            "description_clean": "TypeScript React Next.js Tailwind CSS.",
            "is_duplicate": False,
        },
    ]

    extracted_rows = [
        {
            "job_uid": "j1",
            "role_category": "Backend",
            "seniority": "Senior",
            "min_years_exp": 5,
            "work_mode": "Hybrid",
            "programming_languages": ["Go", "SQL"],
            "frameworks_libraries": ["Gin"],
            "databases": ["PostgreSQL", "Redis"],
            "cloud_devops_tools": ["Kubernetes", "Docker"],
            "architecture_concepts": ["Microservices"],
            "ai_dev_tools": ["GitHub Copilot"],
            "soft_skills": ["Communication", "Leadership"],
            "ats_keywords": ["Go", "PostgreSQL", "Kubernetes", "Microservices"],
            "english_proficiency": "Required",
            "degree_required": True,
            "llm_model": "gemini-2.5-flash",
        },
        {
            "job_uid": "j2",
            "role_category": "Backend",
            "seniority": "Mid",
            "min_years_exp": 2,
            "work_mode": "Onsite",
            "programming_languages": ["Go"],
            "frameworks_libraries": ["Echo"],
            "databases": ["PostgreSQL"],
            "cloud_devops_tools": ["Docker"],
            "architecture_concepts": ["REST API"],
            "ai_dev_tools": [],
            "soft_skills": ["Teamwork"],
            "ats_keywords": ["Go", "PostgreSQL", "Docker"],
            "english_proficiency": "Plus",
            "degree_required": True,
            "llm_model": "gemini-2.5-flash",
        },
        {
            "job_uid": "j3",
            "role_category": "Full Stack",
            "seniority": "Mid",
            "min_years_exp": 3,
            "work_mode": "Hybrid",
            "programming_languages": ["TypeScript", "JavaScript"],
            "frameworks_libraries": ["React", "Node.js"],
            "databases": ["PostgreSQL"],
            "cloud_devops_tools": ["AWS"],
            "architecture_concepts": ["REST API"],
            "ai_dev_tools": ["Cursor"],
            "soft_skills": ["Communication", "Problem Solving"],
            "ats_keywords": ["TypeScript", "React", "Node.js", "PostgreSQL"],
            "english_proficiency": "Not Mentioned",
            "degree_required": False,
            "llm_model": "gemini-2.5-flash",
        },
        {
            "job_uid": "j4",
            "role_category": "Frontend",
            "seniority": "Junior",
            "min_years_exp": 1,
            "work_mode": "Remote",
            "programming_languages": ["TypeScript"],
            "frameworks_libraries": ["React", "Next.js", "Tailwind CSS"],
            "databases": [],
            "cloud_devops_tools": [],
            "architecture_concepts": [],
            "ai_dev_tools": ["GitHub Copilot"],
            "soft_skills": ["Teamwork"],
            "ats_keywords": ["TypeScript", "React", "Next.js"],
            "english_proficiency": "Required",
            "degree_required": False,
            "llm_model": "gemini-2.5-flash",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(conn, clean_rows)
        upsert_extracted_jobs(conn, extracted_rows)
        yield conn


def test_summary_kpis_and_filters(populated_analytics_conn) -> None:
    """Summary KPIs should aggregate counts, median salary, and remote/hybrid share."""
    from loker_pulse.analytics.queries import MarketFilters, get_summary_kpis

    kpis = get_summary_kpis(populated_analytics_conn)
    assert kpis["total_jobs"] == 4
    assert kpis["jobs_with_salary"] == 3
    # Midpoints: j1=25M, j2=15M, j3=12M => median = 15M
    assert kpis["median_salary_idr"] == 15_000_000
    # Hybrid (j1, j3) + Remote (j4) = 3 / 4 = 75.0%
    assert kpis["remote_hybrid_pct"] == pytest.approx(75.0)

    filtered = get_summary_kpis(
        populated_analytics_conn,
        filters=MarketFilters(role_categories=["Backend"]),
    )
    assert filtered["total_jobs"] == 2
    assert filtered["jobs_with_salary"] == 2
    # Midpoints: j1=25M, j2=15M => median = 20M
    assert filtered["median_salary_idr"] == 20_000_000
    assert filtered["remote_hybrid_pct"] == pytest.approx(50.0)


def test_top_skills_and_cooccurrence_matrix(populated_analytics_conn) -> None:
    """Top skills and co-occurrence matrix should accurately reflect UNNEST counts."""
    from loker_pulse.analytics.queries import get_skill_cooccurrence, get_top_skills

    langs = get_top_skills(populated_analytics_conn, "programming_languages", limit=10)
    counts = dict(zip(langs["skill"], langs["job_count"], strict=True))
    assert counts["Go"] == 2
    assert counts["TypeScript"] == 2

    matrix = get_skill_cooccurrence(populated_analytics_conn, top_n=10)
    # Go appears with PostgreSQL in j1 and j2 (count=2)
    assert matrix.loc["Go", "PostgreSQL"] == 2
    assert matrix.loc["TypeScript", "React"] == 2
    assert matrix.loc["Go", "Go"] == 2


def test_salary_benchmarks_and_search(populated_analytics_conn) -> None:
    """Salary benchmarks should compute P25/Median/P75 and reject invalid columns."""
    from loker_pulse.analytics.queries import (
        get_salary_benchmarks,
        get_top_skills,
        search_job_listings,
    )

    bench = get_salary_benchmarks(populated_analytics_conn, group_by="role_category")
    backend_row = bench[bench["group_name"] == "Backend"].iloc[0]
    assert backend_row["sample_count"] == 2
    assert backend_row["median_idr"] == pytest.approx(20_000_000)

    results = search_job_listings(populated_analytics_conn, search_text="Kubernetes")
    assert len(results) == 1
    assert results.iloc[0]["title"] == "Senior Backend Engineer (Go)"

    with pytest.raises(ValueError):
        get_top_skills(populated_analytics_conn, "invalid_col; DROP TABLE raw_jobs")


def test_summary_kpis_ignore_unextracted_and_unspecified_work_mode() -> None:
    """remote_hybrid_pct should divide only by postings with a known work mode."""
    from loker_pulse.analytics.queries import get_summary_kpis
    from loker_pulse.db import (
        get_connection,
        init_db,
        upsert_clean_jobs,
        upsert_extracted_jobs,
    )

    clean_rows = [
        {
            "job_uid": "k1",
            "source": "linkedin",
            "url": "https://example.com/k1",
            "title": "Backend Engineer",
            "company_normalized": "acme",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Go backend role.",
            "is_duplicate": False,
        },
        {
            "job_uid": "k2",
            "source": "indeed",
            "url": "https://example.com/k2",
            "title": "Frontend Engineer",
            "company_normalized": "beta",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 11),
            "description_clean": "React frontend role.",
            "is_duplicate": False,
        },
        {
            "job_uid": "k3",
            "source": "seek",
            "url": "https://example.com/k3",
            "title": "DevOps Engineer",
            "company_normalized": "gamma",
            "city_normalized": "Bandung",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 12),
            "description_clean": "Kubernetes role with no work mode.",
            "is_duplicate": False,
        },
        {
            "job_uid": "k4",
            "source": "linkedin",
            "url": "https://example.com/k4",
            "title": "Unextracted Engineer",
            "company_normalized": "delta",
            "city_normalized": "Surabaya",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 13),
            "description_clean": "Not yet extracted.",
            "is_duplicate": False,
        },
    ]
    extracted_rows = [
        {
            "job_uid": "k1",
            "role_category": "Backend",
            "seniority": "Mid",
            "work_mode": "Remote",
            "english_proficiency": "Plus",
        },
        {
            "job_uid": "k2",
            "role_category": "Frontend",
            "seniority": "Mid",
            "work_mode": "Onsite",
            "english_proficiency": "Plus",
        },
        {
            "job_uid": "k3",
            "role_category": "DevOps/Cloud",
            "seniority": "Senior",
            "work_mode": "Unspecified",
            "english_proficiency": "Not Mentioned",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(conn, clean_rows)
        upsert_extracted_jobs(conn, extracted_rows)

        kpis = get_summary_kpis(conn)
        assert kpis["total_jobs"] == 4
        assert kpis["extracted_jobs"] == 3
        assert kpis["work_mode_known_jobs"] == 2
        # 1 Remote out of 2 postings with known work mode (k1 Remote, k2 Onsite) = 50.0%
        assert kpis["remote_hybrid_pct"] == pytest.approx(50.0)


def test_summary_kpis_returns_none_remote_pct_when_no_work_mode_disclosed() -> None:
    """When no postings disclose work mode, remote_hybrid_pct should be None."""
    from loker_pulse.analytics.queries import get_summary_kpis
    from loker_pulse.db import get_connection, init_db, upsert_clean_jobs

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(
            conn,
            [
                {
                    "job_uid": "u1",
                    "source": "linkedin",
                    "url": "https://example.com/u1",
                    "title": "Software Engineer",
                    "company_normalized": "acme",
                    "city_normalized": "Jakarta",
                    "salary_min_idr_mo": None,
                    "salary_max_idr_mo": None,
                    "posted_at": date(2026, 12, 10),
                    "description_clean": "Unextracted job.",
                    "is_duplicate": False,
                }
            ],
        )

        kpis = get_summary_kpis(conn)
        assert kpis["total_jobs"] == 1
        assert kpis["extracted_jobs"] == 0
        assert kpis["work_mode_known_jobs"] == 0
        assert kpis["remote_hybrid_pct"] is None


def test_exclude_other_roles_filters_non_swe_and_other_category() -> None:
    """exclude_other_roles should hide role_category='Other' and is_swe_relevant=False rows."""
    from loker_pulse.analytics.queries import (
        MarketFilters,
        get_filter_options,
        get_summary_kpis,
    )
    from loker_pulse.db import (
        get_connection,
        init_db,
        upsert_clean_jobs,
        upsert_extracted_jobs,
    )

    clean_rows = [
        {
            "job_uid": "r1",
            "source": "indeed",
            "url": "https://example.com/r1",
            "title": "Backend Engineer",
            "company_normalized": "acme",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 20_000_000,
            "salary_max_idr_mo": 30_000_000,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Go role.",
            "is_duplicate": False,
            "is_swe_relevant": True,
        },
        {
            "job_uid": "r2",
            "source": "indeed",
            "url": "https://example.com/r2",
            "title": "Sales Executive",
            "company_normalized": "beta",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 6_000_000,
            "salary_max_idr_mo": 8_000_000,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Sales role extracted as Other.",
            "is_duplicate": False,
            "is_swe_relevant": True,
        },
        {
            "job_uid": "r3",
            "source": "indeed",
            "url": "https://example.com/r3",
            "title": "Piping Engineer",
            "company_normalized": "gamma",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 8_000_000,
            "salary_max_idr_mo": 10_000_000,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Unextracted non-SWE role.",
            "is_duplicate": False,
            "is_swe_relevant": False,
        },
    ]
    extracted_rows = [
        {
            "job_uid": "r1",
            "role_category": "Backend",
            "seniority": "Senior",
            "work_mode": "Remote",
            "english_proficiency": "Plus",
        },
        {
            "job_uid": "r2",
            "role_category": "Other",
            "seniority": "Mid",
            "work_mode": "Onsite",
            "english_proficiency": "Plus",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(conn, clean_rows)
        upsert_extracted_jobs(conn, extracted_rows)

        all_kpis = get_summary_kpis(conn, filters=MarketFilters(exclude_other_roles=False))
        assert all_kpis["total_jobs"] == 3

        swe_kpis = get_summary_kpis(conn, filters=MarketFilters(exclude_other_roles=True))
        assert swe_kpis["total_jobs"] == 1
        assert swe_kpis["median_salary_idr"] == 25_000_000

        swe_opts = get_filter_options(conn, exclude_other_roles=True)
        assert "Other" not in swe_opts["role_category"]
        assert "Backend" in swe_opts["role_category"]


def test_skill_cooccurrence_runs_single_query_and_preserves_order(
    populated_analytics_conn,
) -> None:
    """get_skill_cooccurrence should execute one SQL query and order skills by frequency."""
    from loker_pulse.analytics.queries import get_skill_cooccurrence

    class CountingConn:
        def __init__(self, inner) -> None:
            self._inner = inner
            self.calls = 0

        def execute(self, *args, **kwargs):
            self.calls += 1
            return self._inner.execute(*args, **kwargs)

    spy = CountingConn(populated_analytics_conn)
    matrix = get_skill_cooccurrence(spy, top_n=5)  # type: ignore[arg-type]
    assert spy.calls == 1
    assert list(matrix.index) == list(matrix.columns)
    diag = [int(matrix.loc[s, s]) for s in matrix.index]
    assert diag == sorted(diag, reverse=True)


def test_search_job_listings_escapes_sql_wildcards(populated_analytics_conn) -> None:
    """Literal '%' and '_' in search text must not behave as SQL LIKE wildcards."""
    from loker_pulse.analytics.queries import search_job_listings

    assert search_job_listings(populated_analytics_conn, search_text="%").empty
    assert search_job_listings(populated_analytics_conn, search_text="____").empty


def test_search_job_listings_searches_all_skill_columns_and_date_salary_filters(
    populated_analytics_conn,
) -> None:
    """Explorer search should match tech-stack arrays and honor salary/date filters."""
    from loker_pulse.analytics.queries import (
        MarketFilters,
        get_date_bounds,
        search_job_listings,
    )

    # 'Tailwind CSS' is only in frameworks_libraries (not in ats_keywords of j4!)
    fw_hits = search_job_listings(populated_analytics_conn, search_text="Tailwind CSS")
    assert len(fw_hits) == 1
    assert fw_hits.iloc[0]["title"] == "Frontend Engineer"
    assert "job_uid" in fw_hits.columns
    assert "description_clean" in fw_hits.columns
    assert "frameworks_libraries" in fw_hits.columns

    # Salary-only excludes j4 (which has NULL salary)
    sal_only = search_job_listings(
        populated_analytics_conn,
        filters=MarketFilters(salary_only=True),
    )
    assert len(sal_only) == 3

    # Date bounds & date filter
    min_d, max_d = get_date_bounds(populated_analytics_conn)
    assert min_d == date(2026, 12, 10)
    assert max_d == date(2026, 12, 13)
    recent = search_job_listings(
        populated_analytics_conn,
        filters=MarketFilters(posted_after=date(2026, 12, 12)),
    )
    assert len(recent) == 2


def test_market_and_skill_trends_aggregate_by_period(populated_analytics_conn) -> None:
    """Trend queries should group posting volume, salary, and top skills by day or week."""
    from loker_pulse.analytics.queries import get_market_trends, get_skill_trends

    daily = get_market_trends(populated_analytics_conn, bucket="day")
    assert daily["job_count"].sum() == 4
    assert "median_salary_idr" in daily.columns
    assert "remote_hybrid_pct" in daily.columns

    weekly = get_market_trends(populated_analytics_conn, bucket="week")
    assert weekly["job_count"].sum() == 4

    skill_trends = get_skill_trends(
        populated_analytics_conn,
        skill_column="programming_languages",
        top_n=3,
        bucket="day",
    )
    assert not skill_trends.empty
    assert {"period_start", "skill", "job_count"}.issubset(skill_trends.columns)
