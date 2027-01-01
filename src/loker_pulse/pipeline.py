"""Thread-safe background pipeline execution service for the LokerPulse web app."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from loker_pulse.config import Settings, get_settings
from loker_pulse.db import get_connection, init_schema, record_pipeline_run
from loker_pulse.extraction.extractor import (
    FatalExtractionError,
    MissingAPIKeyError,
    extract_pending_jobs,
)
from loker_pulse.ingestion.scraper import scrape_indonesia_jobs
from loker_pulse.processing.deduplicator import run_clean_pipeline
from loker_pulse.seed import seed_demo_data

PipelineStatus = Literal["idle", "running", "completed", "cancelled", "failed"]

_MAX_LOG_LINES = 200
_REGISTRY_LOCK = threading.Lock()
_MANAGERS: dict[str, PipelineManager] = {}


class PipelineBusyError(RuntimeError):
    """Raised when attempting to start a pipeline run while another is active."""


@dataclass(frozen=True)
class PipelineSnapshot:
    """Immutable view of the latest pipeline execution state for UI rendering."""

    run_id: int = 0
    operation: str = "idle"
    status: PipelineStatus = "idle"
    message: str = "Ready to run."
    progress: float = 0.0
    started_at: datetime | None = None
    finished_at: datetime | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    logs: tuple[str, ...] = ()
    data_version: int = 0


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _format_log_line(message: str) -> str:
    timestamp = _now_utc().strftime("%H:%M:%S UTC")
    return f"[{timestamp}] {message}"


def _clamp_progress(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _stage_progress(
    done: int,
    total: int,
    start: float,
    end: float,
) -> float:
    if total <= 0:
        return end
    ratio = max(0.0, min(1.0, done / total))
    return start + (end - start) * ratio


def resolve_runtime_settings(
    base: Settings | None = None,
    *,
    llm_provider: Literal["gemini", "openai"] | None = None,
    llm_model: str | None = None,
    api_key: str | None = None,
    request_delay_sec: float | None = None,
    usd_to_idr_rate: float | None = None,
) -> Settings:
    """Build an in-memory Settings copy with optional UI overrides (never touches disk)."""
    cfg = get_settings() if base is None else base
    updates: dict[str, Any] = {}

    effective_provider = cfg.llm_provider
    if llm_provider is not None:
        effective_provider = llm_provider
        updates["llm_provider"] = llm_provider

    if llm_model is not None and llm_model.strip():
        updates["llm_model"] = llm_model.strip()

    if api_key is not None and api_key.strip():
        clean_key = api_key.strip()
        if effective_provider == "gemini":
            updates["gemini_api_key"] = clean_key
        else:
            updates["openai_api_key"] = clean_key

    if request_delay_sec is not None:
        updates["llm_request_delay_sec"] = max(0.0, float(request_delay_sec))

    if usd_to_idr_rate is not None:
        updates["usd_to_idr_rate"] = float(usd_to_idr_rate)

    if not updates:
        return cfg

    return Settings.model_validate({**cfg.model_dump(), **updates})


def has_configured_api_key(settings: Settings) -> bool:
    """Return True if the active LLM provider has a non-empty API key configured."""
    if settings.llm_provider == "gemini":
        return bool(settings.gemini_api_key.strip())
    return bool(settings.openai_api_key.strip())


ProgressCallback = Callable[[float, str], None]
TaskRunner = Callable[[ProgressCallback, threading.Event], dict[str, Any]]


class PipelineManager:
    """Coordinates a single background ETL worker per DuckDB database file."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._logs: deque[str] = deque(maxlen=_MAX_LOG_LINES)
        self._snapshot = PipelineSnapshot()
        self._data_version = 0
        self._run_counter = 0

    def is_running(self) -> bool:
        """Return True if a background pipeline job is currently executing."""
        with self._lock:
            return self._snapshot.status == "running"

    def get_data_version(self) -> int:
        """Return the monotonic counter incremented after data-modifying pipeline runs."""
        with self._lock:
            return self._data_version

    def get_snapshot(self) -> PipelineSnapshot:
        """Return an immutable snapshot of current status, progress, summary, and logs."""
        with self._lock:
            return PipelineSnapshot(
                run_id=self._snapshot.run_id,
                operation=self._snapshot.operation,
                status=self._snapshot.status,
                message=self._snapshot.message,
                progress=self._snapshot.progress,
                started_at=self._snapshot.started_at,
                finished_at=self._snapshot.finished_at,
                summary=dict(self._snapshot.summary),
                error=self._snapshot.error,
                logs=tuple(self._logs),
                data_version=self._data_version,
            )

    def cancel(self) -> bool:
        """Signal the active pipeline run to stop at the next safe checkpoint."""
        with self._lock:
            if self._snapshot.status != "running":
                return False
            self._stop_event.set()
            self._logs.append(_format_log_line("Cancellation requested by user..."))
            self._snapshot = PipelineSnapshot(
                run_id=self._snapshot.run_id,
                operation=self._snapshot.operation,
                status="running",
                message="Cancelling after the current step finishes...",
                progress=self._snapshot.progress,
                started_at=self._snapshot.started_at,
                finished_at=None,
                summary=dict(self._snapshot.summary),
                error=None,
                logs=tuple(self._logs),
                data_version=self._data_version,
            )
            return True

    def wait(self, timeout: float | None = None) -> PipelineSnapshot:
        """Block until the active background thread finishes (mainly for testing)."""
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        return self.get_snapshot()

    def _update_progress(self, progress: float, message: str) -> None:
        with self._lock:
            self._logs.append(_format_log_line(message))
            self._snapshot = PipelineSnapshot(
                run_id=self._snapshot.run_id,
                operation=self._snapshot.operation,
                status=self._snapshot.status,
                message=message,
                progress=_clamp_progress(progress),
                started_at=self._snapshot.started_at,
                finished_at=self._snapshot.finished_at,
                summary=dict(self._snapshot.summary),
                error=self._snapshot.error,
                logs=tuple(self._logs),
                data_version=self._data_version,
            )

    def _start_task(
        self,
        operation: str,
        initial_message: str,
        runner: TaskRunner,
    ) -> PipelineSnapshot:
        with self._lock:
            if self._snapshot.status == "running":
                raise PipelineBusyError(
                    f"Pipeline task '{self._snapshot.operation}' is already running."
                )
            self._run_counter += 1
            run_id = self._run_counter
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._logs.clear()
            started_at = _now_utc()
            self._logs.append(_format_log_line(initial_message))
            self._snapshot = PipelineSnapshot(
                run_id=run_id,
                operation=operation,
                status="running",
                message=initial_message,
                progress=0.0,
                started_at=started_at,
                finished_at=None,
                summary={},
                error=None,
                logs=tuple(self._logs),
                data_version=self._data_version,
            )
            snapshot = self._snapshot

            def _worker() -> None:
                status: PipelineStatus = "completed"
                summary: dict[str, Any] = {}
                error_msg: str | None = None
                final_message = f"{operation.replace('_', ' ').title()} completed."
                final_progress = 1.0

                try:
                    summary = runner(self._update_progress, stop_event)
                    if stop_event.is_set():
                        status = "cancelled"
                        final_message = f"{operation.replace('_', ' ').title()} cancelled."
                        with self._lock:
                            final_progress = self._snapshot.progress
                except (MissingAPIKeyError, FatalExtractionError) as exc:
                    status = "failed"
                    error_msg = str(exc)
                    final_message = error_msg
                    with self._lock:
                        final_progress = self._snapshot.progress
                    logger.error("Pipeline '{}' failed: {}", operation, exc)
                except Exception as exc:
                    status = "failed"
                    error_msg = str(exc)
                    final_message = f"Unexpected error: {error_msg}"
                    with self._lock:
                        final_progress = self._snapshot.progress
                    logger.exception("Pipeline '{}' raised unexpected error", operation)
                finally:
                    finished_at = _now_utc()
                    try:
                        with get_connection(self.db_path) as hist_conn:
                            init_schema(hist_conn)
                            record_pipeline_run(
                                hist_conn,
                                run_id=f"{started_at.strftime('%Y%m%dT%H%M%S%f')}-{run_id}",
                                operation=operation,
                                status=status,
                                started_at=started_at,
                                finished_at=finished_at,
                                summary=summary,
                                error=error_msg,
                            )
                    except Exception as hist_exc:
                        logger.warning("Failed to record pipeline run history: {}", hist_exc)
                    with self._lock:
                        self._data_version += 1
                        self._logs.append(_format_log_line(final_message))
                        self._snapshot = PipelineSnapshot(
                            run_id=run_id,
                            operation=operation,
                            status=status,
                            message=final_message,
                            progress=final_progress,
                            started_at=started_at,
                            finished_at=finished_at,
                            summary=dict(summary),
                            error=error_msg,
                            logs=tuple(self._logs),
                            data_version=self._data_version,
                        )
                        self._thread = None

            thread = threading.Thread(
                target=_worker,
                name=f"loker-pulse-{operation}-{run_id}",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return snapshot

    def start_scrape(
        self,
        *,
        sites: Sequence[str],
        queries: Sequence[str],
        results_per_query: int = 50,
        hours_old: int = 168,
    ) -> PipelineSnapshot:
        """Start scraping job postings across selected boards in the background."""
        site_list = [s.strip().lower() for s in sites if s.strip()]
        query_list = [q.strip() for q in queries if q.strip()]

        def _run(report: ProgressCallback, stop_event: threading.Event) -> dict[str, Any]:
            with get_connection(self.db_path) as conn:
                init_schema(conn)
                return scrape_indonesia_jobs(
                    conn,
                    queries=query_list,
                    sites=site_list,
                    results_per_query=results_per_query,
                    hours_old=hours_old,
                    progress_callback=lambda done, total, msg: report(
                        _stage_progress(done, total, 0.0, 1.0),
                        msg,
                    ),
                    stop_event=stop_event,
                )

        return self._start_task(
            "scrape",
            f"Starting scrape for {len(query_list)} queries across {', '.join(site_list)}...",
            _run,
        )

    def start_clean(self, *, settings: Settings | None = None) -> PipelineSnapshot:
        """Start deduplication and IDR salary normalization in the background."""
        cfg = get_settings() if settings is None else settings

        def _run(report: ProgressCallback, stop_event: threading.Event) -> dict[str, Any]:
            report(0.1, "Reading raw jobs and normalizing salaries...")
            with get_connection(self.db_path) as conn:
                init_schema(conn)
                stats = run_clean_pipeline(conn, usd_to_idr=cfg.usd_to_idr_rate)
            report(
                1.0,
                f"Cleaned {stats['raw_count']} raw rows: "
                f"{stats['kept_count']} kept, {stats['duplicates_removed']} duplicates removed.",
            )
            return stats

        return self._start_task("clean", "Starting deduplication and normalization...", _run)

    def start_extract(
        self,
        *,
        limit: int = 100,
        batch_size: int = 10,
        max_workers: int = 1,
        retry_failed: bool = False,
        include_non_swe: bool = False,
        settings: Settings | None = None,
    ) -> PipelineSnapshot:
        """Start LLM structured extraction for pending clean jobs in the background."""
        cfg = get_settings() if settings is None else settings

        def _run(report: ProgressCallback, stop_event: threading.Event) -> dict[str, Any]:
            with get_connection(self.db_path) as conn:
                init_schema(conn)
                report(
                    0.0,
                    f"Starting LLM extraction with {cfg.llm_provider} ({cfg.llm_model})...",
                )
                return extract_pending_jobs(
                    conn,
                    limit=limit,
                    batch_size=batch_size,
                    settings=cfg,
                    max_workers=max_workers,
                    retry_failed=retry_failed,
                    include_non_swe=include_non_swe,
                    progress_callback=lambda done, total, msg: report(
                        _stage_progress(done, total, 0.0, 1.0),
                        msg,
                    ),
                    stop_event=stop_event,
                )

        return self._start_task(
            "extract",
            f"Preparing extraction (limit={limit}, batch_size={batch_size}, "
            f"workers={max_workers})...",
            _run,
        )

    def start_run_all(
        self,
        *,
        sites: Sequence[str],
        queries: Sequence[str],
        results_per_query: int = 50,
        hours_old: int = 168,
        limit: int = 100,
        batch_size: int = 10,
        max_workers: int = 1,
        retry_failed: bool = False,
        include_non_swe: bool = False,
        settings: Settings | None = None,
    ) -> PipelineSnapshot:
        """Run the full ETL pipeline (scrape -> clean -> extract) in the background."""
        cfg = get_settings() if settings is None else settings
        site_list = [s.strip().lower() for s in sites if s.strip()]
        query_list = [q.strip() for q in queries if q.strip()]

        def _run(report: ProgressCallback, stop_event: threading.Event) -> dict[str, Any]:
            combined: dict[str, Any] = {}
            with get_connection(self.db_path) as conn:
                init_schema(conn)

                scrape_summary = scrape_indonesia_jobs(
                    conn,
                    queries=query_list,
                    sites=site_list,
                    results_per_query=results_per_query,
                    hours_old=hours_old,
                    progress_callback=lambda done, total, msg: report(
                        _stage_progress(done, total, 0.0, 0.45),
                        msg,
                    ),
                    stop_event=stop_event,
                )
                combined["scrape"] = scrape_summary
                if stop_event.is_set():
                    return combined

                report(0.47, "Deduplicating listings and normalizing salaries...")
                clean_stats = run_clean_pipeline(conn, usd_to_idr=cfg.usd_to_idr_rate)
                combined["clean"] = clean_stats
                report(
                    0.55,
                    f"Clean finished: {clean_stats['kept_count']} unique jobs "
                    f"({clean_stats['duplicates_removed']} duplicates removed).",
                )
                if stop_event.is_set():
                    return combined

                report(
                    0.55,
                    f"Extracting attributes with {cfg.llm_provider} ({cfg.llm_model})...",
                )
                extract_summary = extract_pending_jobs(
                    conn,
                    limit=limit,
                    batch_size=batch_size,
                    settings=cfg,
                    max_workers=max_workers,
                    retry_failed=retry_failed,
                    include_non_swe=include_non_swe,
                    progress_callback=lambda done, total, msg: report(
                        _stage_progress(done, total, 0.55, 1.0),
                        msg,
                    ),
                    stop_event=stop_event,
                )
                combined["extract"] = extract_summary
                return combined

        return self._start_task(
            "run_all",
            f"Starting full pipeline for {len(query_list)} queries...",
            _run,
        )

    def start_seed_demo(
        self,
        *,
        count: int = 150,
        random_seed: int = 42,
    ) -> PipelineSnapshot:
        """Seed realistic synthetic Indonesian SWE jobs in the background."""

        def _run(report: ProgressCallback, stop_event: threading.Event) -> dict[str, Any]:
            report(0.15, f"Generating {count} synthetic job listings...")
            with get_connection(self.db_path) as conn:
                init_schema(conn)
                result = seed_demo_data(conn, count=count, random_seed=random_seed)
            report(
                1.0,
                f"Seeded {result['seeded_count']} jobs "
                f"(inserted={result['raw_inserted']}, skipped={result['raw_skipped']}).",
            )
            return result

        return self._start_task(
            "seed_demo",
            f"Loading {count} synthetic demo jobs (seed={random_seed})...",
            _run,
        )


def get_pipeline_manager(db_path: str | Path | None = None) -> PipelineManager:
    """Return the process-wide PipelineManager instance for the given DuckDB path."""
    target = get_settings().db_path if db_path is None else Path(db_path)
    key = str(target.resolve())
    with _REGISTRY_LOCK:
        manager = _MANAGERS.get(key)
        if manager is None:
            manager = PipelineManager(target)
            _MANAGERS[key] = manager
        return manager


def reset_pipeline_managers() -> None:
    """Clear the process-wide manager registry (intended for unit tests)."""
    with _REGISTRY_LOCK:
        _MANAGERS.clear()
