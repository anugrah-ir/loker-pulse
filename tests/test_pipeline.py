"""Unit tests for the background PipelineManager service."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest


def test_resolve_runtime_settings_overrides_in_memory_only() -> None:
    """Runtime overrides should update the copy cleanly without mutating the base Settings."""
    from loker_pulse.config import Settings
    from loker_pulse.pipeline import has_configured_api_key, resolve_runtime_settings

    base = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key="",
        openai_api_key="",
        llm_model="gemini-3.5-flash-lite",
        llm_request_delay_sec=4.0,
    )
    assert has_configured_api_key(base) is False

    override = resolve_runtime_settings(
        base,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        api_key="sk-ephemeral",
        request_delay_sec=0.5,
        usd_to_idr_rate=16500.0,
    )
    assert override.llm_provider == "openai"
    assert override.llm_model == "gpt-4o-mini"
    assert override.openai_api_key == "sk-ephemeral"
    assert override.llm_request_delay_sec == 0.5
    assert override.usd_to_idr_rate == 16500.0
    assert has_configured_api_key(override) is True

    # Base remains untouched
    assert base.llm_provider == "gemini"
    assert base.openai_api_key == ""
    assert base.usd_to_idr_rate == 16200.0


def test_pipeline_manager_seed_and_clean_complete_and_bump_version(tmp_path: Path) -> None:
    """seed_demo and clean should execute asynchronously, record summary, and bump version."""
    from loker_pulse.db import get_connection, get_database_stats
    from loker_pulse.pipeline import PipelineManager

    db_file = tmp_path / "pipeline_demo.duckdb"
    manager = PipelineManager(db_file)

    assert manager.get_snapshot().status == "idle"
    assert manager.get_data_version() == 0

    manager.start_seed_demo(count=20, random_seed=11)
    snap_seed = manager.wait(timeout=10)
    assert snap_seed.status == "completed"
    assert snap_seed.progress == 1.0
    assert snap_seed.summary["seeded_count"] == 20
    assert snap_seed.data_version == 1
    assert len(snap_seed.logs) >= 2

    manager.start_clean()
    snap_clean = manager.wait(timeout=10)
    assert snap_clean.status == "completed"
    assert snap_clean.summary["raw_count"] == 20
    assert snap_clean.data_version == 2

    with get_connection(db_file) as conn:
        stats = get_database_stats(conn)
        assert stats["raw_count"] == 20
        assert stats["extracted_count"] == 20


def test_pipeline_manager_extract_missing_key_fails_cleanly(tmp_path: Path) -> None:
    """Missing API key should transition the run to 'failed' with an actionable message."""
    from loker_pulse.config import Settings
    from loker_pulse.pipeline import PipelineManager

    db_file = tmp_path / "pipeline_nokey.duckdb"
    manager = PipelineManager(db_file)
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="", db_path=db_file)

    manager.start_extract(limit=5, batch_size=2, settings=settings)
    snap = manager.wait(timeout=10)
    assert snap.status == "failed"
    assert snap.error is not None
    assert "GEMINI_API_KEY" in snap.error
    assert snap.data_version == 1


def test_pipeline_manager_rejects_concurrent_runs_and_supports_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Concurrent starts should raise PipelineBusyError and cancel() should stop cleanly."""
    from loker_pulse.pipeline import PipelineBusyError, PipelineManager

    started = threading.Event()

    def slow_scrape(conn, *, queries, sites, progress_callback=None, stop_event=None, **kwargs):
        started.set()
        if progress_callback is not None:
            progress_callback(0, len(queries), "Working on query 1")
        assert stop_event is not None
        stop_event.wait(timeout=5.0)
        return {
            "queries_run": 1,
            "queries_failed": 0,
            "fetched": 0,
            "inserted": 0,
            "skipped": 0,
        }

    monkeypatch.setattr("loker_pulse.pipeline.scrape_indonesia_jobs", slow_scrape)

    db_file = tmp_path / "pipeline_cancel.duckdb"
    manager = PipelineManager(db_file)

    manager.start_scrape(sites=["indeed"], queries=["Backend Developer"])
    assert started.wait(timeout=3.0)
    assert manager.is_running() is True

    with pytest.raises(PipelineBusyError):
        manager.start_clean()

    assert manager.cancel() is True
    snap = manager.wait(timeout=5.0)
    assert snap.status == "cancelled"
    assert manager.cancel() is False


def test_pipeline_manager_run_all_orchestrates_three_stages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """run_all should run scrape -> clean -> extract sequentially and combine summaries."""
    from loker_pulse.config import Settings
    from loker_pulse.pipeline import PipelineManager

    order: list[str] = []

    def fake_scrape(conn, *, progress_callback=None, **kwargs):
        order.append("scrape")
        if progress_callback:
            progress_callback(1, 1, "Scraped")
        return {"queries_run": 1, "queries_failed": 0, "fetched": 5, "inserted": 5, "skipped": 0}

    def fake_clean(conn, **kwargs):
        order.append("clean")
        return {"raw_count": 5, "kept_count": 4, "duplicates_removed": 1}

    def fake_extract(conn, *, progress_callback=None, **kwargs):
        order.append("extract")
        if progress_callback:
            progress_callback(4, 4, "Extracted")
        return {"pending": 4, "extracted": 4, "failed": 0}

    monkeypatch.setattr("loker_pulse.pipeline.scrape_indonesia_jobs", fake_scrape)
    monkeypatch.setattr("loker_pulse.pipeline.run_clean_pipeline", fake_clean)
    monkeypatch.setattr("loker_pulse.pipeline.extract_pending_jobs", fake_extract)

    db_file = tmp_path / "pipeline_all.duckdb"
    settings = Settings(_env_file=None, db_path=db_file)
    manager = PipelineManager(db_file)

    manager.start_run_all(
        sites=["linkedin", "indeed"],
        queries=["Backend Developer"],
        results_per_query=10,
        hours_old=48,
        limit=10,
        batch_size=5,
        settings=settings,
    )
    snap = manager.wait(timeout=10.0)
    assert snap.status == "completed"
    assert order == ["scrape", "clean", "extract"]
    assert snap.summary["scrape"]["inserted"] == 5
    assert snap.summary["clean"]["kept_count"] == 4
    assert snap.summary["extract"]["extracted"] == 4
    assert snap.progress == 1.0


def test_get_pipeline_manager_registry_reuses_instance_per_db(tmp_path: Path) -> None:
    """get_pipeline_manager should return one shared instance per resolved DB path."""
    from loker_pulse.pipeline import get_pipeline_manager, reset_pipeline_managers

    reset_pipeline_managers()
    db_a = tmp_path / "a.duckdb"
    db_b = tmp_path / "b.duckdb"

    m1 = get_pipeline_manager(db_a)
    m2 = get_pipeline_manager(db_a.resolve())
    m3 = get_pipeline_manager(db_b)

    assert m1 is m2
    assert m1 is not m3
    reset_pipeline_managers()


def test_pipeline_manager_extract_forwards_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """start_extract should forward max_workers, retry_failed, and include_non_swe."""
    from loker_pulse.config import Settings
    from loker_pulse.pipeline import PipelineManager

    captured: dict[str, object] = {}

    def fake_extract(conn, **kwargs):
        captured.update(kwargs)
        return {"pending": 0, "extracted": 0, "failed": 0}

    monkeypatch.setattr("loker_pulse.pipeline.extract_pending_jobs", fake_extract)
    db_file = tmp_path / "extract_opts.duckdb"
    manager = PipelineManager(db_file)
    manager.start_extract(
        limit=10,
        batch_size=5,
        max_workers=3,
        retry_failed=True,
        include_non_swe=True,
        settings=Settings(_env_file=None, db_path=db_file),
    )
    snap = manager.wait(timeout=10.0)
    assert snap.status == "completed"
    assert captured["max_workers"] == 3
    assert captured["retry_failed"] is True
    assert captured["include_non_swe"] is True


def test_pipeline_manager_persists_run_history_to_duckdb(tmp_path: Path) -> None:
    """Completed pipeline runs should be persisted in the pipeline_runs table."""
    from loker_pulse.db import get_connection, get_recent_pipeline_runs
    from loker_pulse.pipeline import PipelineManager

    db_file = tmp_path / "history.duckdb"
    manager = PipelineManager(db_file)
    manager.start_seed_demo(count=15, random_seed=7)
    snap = manager.wait(timeout=10.0)
    assert snap.status == "completed"

    with get_connection(db_file, read_only=True) as conn:
        runs = get_recent_pipeline_runs(conn, limit=10)
    assert len(runs) == 1
    assert runs.iloc[0]["operation"] == "seed_demo"
    assert runs.iloc[0]["status"] == "completed"
