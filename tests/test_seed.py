"""Tests for synthetic Indonesian tech job demo data generator."""


def test_seed_demo_data_populates_all_tables_idempotently() -> None:
    """Seeding demo jobs should populate raw, clean, and extracted tables cleanly."""
    from loker_pulse.analytics.queries import (
        get_salary_benchmarks,
        get_skill_cooccurrence,
        get_summary_kpis,
        get_top_skills,
    )
    from loker_pulse.db import get_connection, init_db
    from loker_pulse.seed import seed_demo_data

    with get_connection(":memory:") as conn:
        init_db(conn)
        result1 = seed_demo_data(conn, count=100, random_seed=42)
        assert result1["seeded_count"] == 100

        # Idempotent when run a second time with same seed/count
        result2 = seed_demo_data(conn, count=100, random_seed=42)
        assert result2["seeded_count"] == 100

        assert conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM clean_jobs").fetchone()[0] == 100
        assert conn.execute("SELECT COUNT(*) FROM extracted_jobs").fetchone()[0] == 100

        kpis = get_summary_kpis(conn)
        assert kpis["total_jobs"] == 100
        assert 40 <= kpis["jobs_with_salary"] <= 90
        assert kpis["median_salary_idr"] is not None
        assert 5_000_000 <= kpis["median_salary_idr"] <= 60_000_000

        top_langs = get_top_skills(conn, "programming_languages", limit=10)
        assert not top_langs.empty
        cooc = get_skill_cooccurrence(conn, top_n=10)
        assert not cooc.empty
        bench = get_salary_benchmarks(conn, group_by="role_category")
        assert not bench.empty


def test_seed_demo_data_defaults_to_today() -> None:
    """Demo seed should anchor posted_at dates to today rather than a stale hardcoded date."""
    from datetime import date, timedelta

    from loker_pulse.db import get_connection, init_db
    from loker_pulse.seed import seed_demo_data

    with get_connection(":memory:") as conn:
        init_db(conn)
        seed_demo_data(conn, count=20, random_seed=99)
        min_d, max_d = conn.execute(
            "SELECT MIN(posted_at), MAX(posted_at) FROM clean_jobs"
        ).fetchone()
    today = date.today()
    assert today - timedelta(days=29) <= min_d <= today
    assert today - timedelta(days=29) <= max_d <= today
