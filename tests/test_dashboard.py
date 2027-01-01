"""Tests for the LokerPulse multipage Streamlit web app using AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def test_dashboard_auto_initializes_and_loads_demo_without_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing DB should auto-initialize and let users load demo data via one button click."""
    from loker_pulse.pipeline import reset_pipeline_managers

    reset_pipeline_managers()
    missing_db = tmp_path / "missing.duckdb"
    monkeypatch.setenv("DB_PATH", str(missing_db))

    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert missing_db.exists()
    assert len(at.info) >= 1
    assert at.button(key="overview_load_demo_btn").label == "Load demo data (150 jobs)"

    # Click the in-app button and confirm dashboard populates with zero CLI usage
    at.button(key="overview_load_demo_btn").click().run(timeout=30)
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "150"
    reset_pipeline_managers()


def test_dashboard_renders_all_tabs_with_seeded_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Overview page should render metrics, charts, filters, and job explorer with seeded data."""
    from loker_pulse.db import get_connection, init_db
    from loker_pulse.pipeline import reset_pipeline_managers
    from loker_pulse.seed import seed_demo_data

    reset_pipeline_managers()
    db_file = tmp_path / "dashboard_demo.duckdb"
    with get_connection(db_file) as conn:
        init_db(conn)
        seed_demo_data(conn, count=40, random_seed=7)

    monkeypatch.setenv("DB_PATH", str(db_file))
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    assert len(at.metric) == 4
    assert at.metric[0].value == "40"
    assert len(at.tabs) == 5
    assert len(at.sidebar.multiselect) >= 5

    at.session_state["overview_tabs"] = "Resume & ATS explorer"
    at.run()
    assert not at.exception
    at.text_input(key="explorer_search").input("Backend").run()
    assert not at.exception
    reset_pipeline_managers()


def test_dashboard_shows_partial_extraction_banner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Overview page should inform users when some unique clean jobs await extraction."""
    from datetime import date

    from loker_pulse.db import get_connection, init_db, upsert_clean_jobs
    from loker_pulse.pipeline import reset_pipeline_managers
    from loker_pulse.seed import seed_demo_data

    reset_pipeline_managers()
    db_file = tmp_path / "partial_extract.duckdb"
    with get_connection(db_file) as conn:
        init_db(conn)
        seed_demo_data(conn, count=10, random_seed=3)
        upsert_clean_jobs(
            conn,
            [
                {
                    "job_uid": "unextracted-1",
                    "source": "indeed",
                    "url": "https://example.com/u1",
                    "title": "Backend Engineer",
                    "company_normalized": "acme",
                    "city_normalized": "Jakarta",
                    "salary_min_idr_mo": None,
                    "salary_max_idr_mo": None,
                    "posted_at": date(2026, 12, 18),
                    "description_clean": "Go and PostgreSQL.",
                    "is_duplicate": False,
                }
            ],
        )

    monkeypatch.setenv("DB_PATH", str(db_file))
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("10 of 11" in info.value for info in at.info)
    reset_pipeline_managers()


def test_dashboard_hide_other_roles_toggle_filters_non_swe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Sidebar toggle should exclude 'Other' / non-SWE jobs by default and include when off."""
    from datetime import date

    from loker_pulse.db import (
        get_connection,
        init_db,
        upsert_clean_jobs,
        upsert_extracted_jobs,
    )
    from loker_pulse.pipeline import reset_pipeline_managers
    from loker_pulse.seed import seed_demo_data

    reset_pipeline_managers()
    db_file = tmp_path / "toggle_other.duckdb"
    with get_connection(db_file) as conn:
        init_db(conn)
        seed_demo_data(conn, count=10, random_seed=5)
        upsert_clean_jobs(
            conn,
            [
                {
                    "job_uid": "other-1",
                    "source": "indeed",
                    "url": "https://example.com/o1",
                    "title": "Mechanical Design Engineer",
                    "company_normalized": "mesin",
                    "city_normalized": "Jakarta",
                    "salary_min_idr_mo": None,
                    "salary_max_idr_mo": None,
                    "posted_at": date(2026, 12, 18),
                    "description_clean": "CAD drawings.",
                    "is_duplicate": False,
                    "is_swe_relevant": False,
                }
            ],
        )
        upsert_extracted_jobs(
            conn,
            [
                {
                    "job_uid": "other-1",
                    "role_category": "Other",
                    "seniority": "Mid",
                    "work_mode": "Onsite",
                    "english_proficiency": "Not Mentioned",
                }
            ],
        )

    monkeypatch.setenv("DB_PATH", str(db_file))
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert at.metric[0].value == "10"

    at.sidebar.toggle(key="filter_exclude_other").set_value(False).run()
    assert not at.exception
    assert at.metric[0].value == "11"
    reset_pipeline_managers()


def test_pipeline_page_shows_dead_letter_reset_button(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pipeline page should surface dead-letter count and allow resetting failed rows."""
    from datetime import date

    from loker_pulse.db import (
        get_connection,
        get_database_stats,
        init_db,
        record_extraction_failure,
        upsert_clean_jobs,
    )
    from loker_pulse.pipeline import reset_pipeline_managers

    reset_pipeline_managers()
    db_file = tmp_path / "dead_letter_ui.duckdb"
    with get_connection(db_file) as conn:
        init_db(conn)
        upsert_clean_jobs(
            conn,
            [
                {
                    "job_uid": "dl-1",
                    "source": "indeed",
                    "url": "https://example.com/dl1",
                    "title": "Backend Engineer",
                    "company_normalized": "acme",
                    "city_normalized": "Jakarta",
                    "posted_at": date(2026, 12, 18),
                    "description_clean": "Go role.",
                    "is_duplicate": False,
                    "is_swe_relevant": True,
                }
            ],
        )
        record_extraction_failure(conn, "dl-1", "Bad JSON", max_attempts=1, prompt_version="v1")

    monkeypatch.setenv("DB_PATH", str(db_file))
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    at.switch_page("app_pages/pipeline.py").run(timeout=20)
    assert not at.exception
    assert at.metric[3].value == "0"
    assert any("dead-letter" in cap.value.lower() for cap in at.caption)

    at.button(key="pipeline_reset_failed_btn").click().run(timeout=20)
    assert not at.exception
    assert at.metric[3].value == "1"

    with get_connection(db_file, read_only=True) as conn:
        assert get_database_stats(conn)["dead_letter_count"] == 0
    reset_pipeline_managers()


def test_pipeline_page_enforces_optional_admin_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When PIPELINE_ADMIN_TOKEN is set, mutation controls stay locked until unlocked."""
    from loker_pulse.pipeline import reset_pipeline_managers

    reset_pipeline_managers()
    db_file = tmp_path / "auth_ui.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("PIPELINE_ADMIN_TOKEN", "secret-pass-42")

    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    at.switch_page("app_pages/pipeline.py").run(timeout=20)
    assert not at.exception
    assert len(at.form) == 0

    at.text_input(key="pipeline_admin_token_input").set_value("wrong").run(timeout=20)
    assert len(at.form) == 0
    assert any("invalid" in err.value.lower() for err in at.error)

    at.text_input(key="pipeline_admin_token_input").set_value("secret-pass-42").run(timeout=20)
    assert not at.exception
    assert len(at.form) >= 1
    reset_pipeline_managers()


def test_pipeline_page_llm_override_updates_model_live_outside_form(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Switching LLM provider outside forms should update default model immediately."""
    from loker_pulse.pipeline import reset_pipeline_managers

    reset_pipeline_managers()
    db_file = tmp_path / "llm_override_ui.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")

    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    at.switch_page("app_pages/pipeline.py").run(timeout=20)
    assert not at.exception

    assert at.selectbox(key="llm_override_provider").value == "gemini"
    assert at.text_input(key="llm_override_model").value == "gemini-3.5-flash-lite"

    at.selectbox(key="llm_override_provider").select("openai").run(timeout=20)
    assert not at.exception
    assert at.text_input(key="llm_override_model").value == "gpt-4o-mini"
    reset_pipeline_managers()


def test_resume_matcher_page_analyzes_pasted_skills(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resume matcher page should detect skills from pasted text and render gap metrics."""
    from loker_pulse.db import get_connection, init_db
    from loker_pulse.pipeline import reset_pipeline_managers
    from loker_pulse.seed import seed_demo_data

    reset_pipeline_managers()
    db_file = tmp_path / "resume_ui.duckdb"
    with get_connection(db_file) as conn:
        init_db(conn)
        seed_demo_data(conn, count=25, random_seed=12)

    monkeypatch.setenv("DB_PATH", str(db_file))
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    at.switch_page("app_pages/resume.py").run(timeout=20)
    assert not at.exception

    at.text_area(key="resume_pasted_text").set_value(
        "Experienced in Go, PostgreSQL, Docker, and React."
    ).run(timeout=20)
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "25"
    reset_pipeline_managers()


def test_pipeline_page_renders_and_triggers_seed_and_clean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Data pipeline page should expose browser controls and execute seed/clean tasks."""
    from loker_pulse.pipeline import get_pipeline_manager, reset_pipeline_managers

    reset_pipeline_managers()
    db_file = tmp_path / "pipeline_ui.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))

    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    at.switch_page("app_pages/pipeline.py").run(timeout=20)
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "0"
    assert len(at.tabs) == 5

    # Submit the Demo data form to seed 20 jobs via the browser UI
    at.number_input(key="demo_count").set_value(20)
    at.form(key="form_seed_demo").form_submit_button[0].click().run(timeout=20)
    assert not at.exception

    manager = get_pipeline_manager(db_file)
    snap = manager.wait(timeout=15)
    assert snap.status == "completed"

    # Rerun page to verify updated DB metrics reflect seeded data
    at.run(timeout=20)
    assert not at.exception
    assert at.metric[0].value == "20"
    assert at.metric[1].value == "20"
    assert at.metric[2].value == "20"
    assert at.metric[3].value == "0"

    # Trigger clean & deduplicate form
    at.form(key="form_clean").form_submit_button[0].click().run(timeout=20)
    assert not at.exception
    snap_clean = manager.wait(timeout=15)
    assert snap_clean.status == "completed"
    reset_pipeline_managers()
