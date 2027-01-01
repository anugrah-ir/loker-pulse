"""Tests for LokerPulse Typer CLI commands."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()


def test_cli_init_db_and_seed_demo_and_clean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """init-db, seed-demo, and clean CLI commands should run idempotently."""
    from loker_pulse.cli import app
    from loker_pulse.db import get_connection

    db_file = tmp_path / "cli_test.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))

    res_init = runner.invoke(app, ["init-db"])
    assert res_init.exit_code == 0, res_init.output
    assert db_file.exists()

    res_seed = runner.invoke(app, ["seed-demo", "--count", "25"])
    assert res_seed.exit_code == 0, res_seed.output
    assert "25" in res_seed.output

    res_clean = runner.invoke(app, ["clean"])
    assert res_clean.exit_code == 0, res_clean.output

    with get_connection(db_file, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM raw_jobs").fetchone()[0] == 25
        assert conn.execute("SELECT COUNT(*) FROM clean_jobs").fetchone()[0] == 25
        assert conn.execute("SELECT COUNT(*) FROM extracted_jobs").fetchone()[0] == 25


def test_cli_extract_missing_api_key_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """extract without GEMINI_API_KEY should output an actionable message and exit code 1."""
    from loker_pulse.cli import app

    db_file = tmp_path / "extract_test.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")

    assert runner.invoke(app, ["init-db"]).exit_code == 0
    res = runner.invoke(app, ["extract", "--limit", "5", "--batch-size", "2"])
    assert res.exit_code == 1
    assert "GEMINI_API_KEY" in res.output


def test_cli_scrape_and_run_all_with_mocked_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """scrape and run-all should orchestrate ingestion, cleaning, and extraction cleanly."""
    from loker_pulse.cli import app

    db_file = tmp_path / "run_all.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))

    called: list[str] = []

    def fake_scrape(conn, **kwargs):
        called.append("scrape")
        assert kwargs["sites"] == ["linkedin", "indeed"]
        assert kwargs["queries"] == ["Backend Developer"]
        assert kwargs["results_per_query"] == 10
        assert kwargs["hours_old"] == 48
        return {"queries_run": 1, "queries_failed": 0, "fetched": 2, "inserted": 2, "skipped": 0}

    def fake_clean(conn, **kwargs):
        called.append("clean")
        return {"raw_count": 2, "kept_count": 2, "duplicates_removed": 0}

    def fake_extract(conn, **kwargs):
        called.append("extract")
        assert kwargs["limit"] == 15
        assert kwargs["batch_size"] == 5
        return {"pending": 2, "extracted": 2, "failed": 0}

    monkeypatch.setattr("loker_pulse.cli.scrape_indonesia_jobs", fake_scrape)
    monkeypatch.setattr("loker_pulse.cli.run_clean_pipeline", fake_clean)
    monkeypatch.setattr("loker_pulse.cli.extract_pending_jobs", fake_extract)

    res_scrape = runner.invoke(
        app,
        [
            "scrape",
            "--sites",
            "linkedin,indeed",
            "--queries",
            "Backend Developer",
            "--results-per-query",
            "10",
            "--hours-old",
            "48",
        ],
    )
    assert res_scrape.exit_code == 0, res_scrape.output
    assert called == ["scrape"]

    called.clear()
    res_all = runner.invoke(
        app,
        [
            "run-all",
            "--sites",
            "linkedin,indeed",
            "--queries",
            "Backend Developer",
            "--results-per-query",
            "10",
            "--hours-old",
            "48",
            "--limit",
            "15",
            "--batch-size",
            "5",
        ],
    )
    assert res_all.exit_code == 0, res_all.output
    assert called == ["scrape", "clean", "extract"]


def test_cli_extract_forwards_concurrency_and_retry_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """extract CLI should forward --max-workers, --retry-failed, and --include-non-swe."""
    from loker_pulse.cli import app

    db_file = tmp_path / "extract_flags.duckdb"
    monkeypatch.setenv("DB_PATH", str(db_file))
    captured: dict[str, object] = {}

    def fake_extract(conn, **kwargs):
        captured.update(kwargs)
        return {"pending": 0, "extracted": 0, "failed": 0}

    monkeypatch.setattr("loker_pulse.cli.extract_pending_jobs", fake_extract)
    res = runner.invoke(
        app,
        ["extract", "--max-workers", "3", "--retry-failed", "--include-non-swe"],
    )
    assert res.exit_code == 0, res.output
    assert captured["max_workers"] == 3
    assert captured["retry_failed"] is True
    assert captured["include_non_swe"] is True
