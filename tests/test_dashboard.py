"""Tests for the LokerPulse Streamlit dashboard using AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def test_dashboard_renders_gracefully_when_db_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dashboard should show a helpful setup message instead of crashing if DB is missing."""
    missing_db = tmp_path / "missing.duckdb"
    monkeypatch.setenv("DB_PATH", str(missing_db))

    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.info) >= 1 or len(at.warning) >= 1


def test_dashboard_renders_all_tabs_with_seeded_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dashboard should render metrics, charts, filters, and job explorer with seeded data."""
    from loker_pulse.db import get_connection, init_db
    from loker_pulse.seed import seed_demo_data

    db_file = tmp_path / "dashboard_demo.duckdb"
    with get_connection(db_file) as conn:
        init_db(conn)
        seed_demo_data(conn, count=40, random_seed=7)

    monkeypatch.setenv("DB_PATH", str(db_file))
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    # Verify KPI metrics and 5 tabs exist
    assert len(at.metric) == 4
    assert at.metric[0].value == "40"
    assert len(at.tabs) == 5

    # Verify sidebar filters exist (role, seniority, work_mode, city, source)
    assert len(at.sidebar.multiselect) >= 5

    # Verify Tab 5 search input filters gracefully without exception
    assert len(at.text_input) >= 1
    at.text_input[0].input("Backend").run()
    assert not at.exception
