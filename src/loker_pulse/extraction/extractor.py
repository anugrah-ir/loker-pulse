"""LLM structured job extraction clients and idempotent DuckDB batch runner."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Protocol

import duckdb
import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from loguru import logger
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from loker_pulse.config import Settings, get_settings
from loker_pulse.db import (
    clear_extraction_state,
    record_extraction_failure,
    reset_failed_extractions,
    upsert_extracted_jobs,
)
from loker_pulse.extraction.prompts import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_extraction_user_prompt,
)
from loker_pulse.extraction.schemas import JobExtraction
from loker_pulse.processing.canonicalizer import canonicalize_extraction_fields

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_FATAL_HTTP_CODES = frozenset({400, 401, 403, 404})
_MAX_RETRY_DELAY_SEC = 120.0
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_FIELD_RE = re.compile(r"['\"]retryDelay['\"]:\s*['\"](\d+(?:\.\d+)?)s['\"]")
_DAILY_QUOTA_RE = re.compile(
    r"(?:GenerateRequestsPerDay|PerDay|per\s+day|daily\s+quota|insufficient_quota|"
    r"billing\s+hard\s+limit|exceeded\s+your\s+current\s+quota)",
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_SCHEMA_UNSUPPORTED_RE = re.compile(
    r"(?:json_schema|response_format|structured\s+output|schema.*not\s+supported)",
    re.IGNORECASE,
)


class MissingAPIKeyError(RuntimeError):
    """Raised when the configured LLM provider lacks a required API key."""


class FatalExtractionError(RuntimeError):
    """Raised on non-retryable configuration/model/auth errors from the LLM API."""


class QuotaExhaustedError(FatalExtractionError):
    """Raised when an LLM provider reports daily or billing quota exhaustion."""


class LLMExtractorClient(Protocol):
    """Protocol implemented by LLM extraction providers."""

    model_name: str

    def extract(
        self,
        *,
        title: str,
        company: str,
        location: str,
        description: str,
    ) -> JobExtraction: ...


def _is_daily_quota_error(exc: BaseException) -> bool:
    if isinstance(exc, QuotaExhaustedError):
        return True
    status_code: int | None = None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status_code = exc.response.status_code
    elif isinstance(exc, genai_errors.APIError):
        status_code = getattr(exc, "code", None)
    if status_code not in (429, 402):
        return False
    return bool(_DAILY_QUOTA_RE.search(str(exc)))


def _is_transient_error(exc: BaseException) -> bool:
    if _is_daily_quota_error(exc):
        return False
    if isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in _TRANSIENT_HTTP_CODES
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code in _TRANSIENT_HTTP_CODES or code is None
    return False


def _is_fatal_api_error(exc: BaseException) -> bool:
    if _is_daily_quota_error(exc):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in _FATAL_HTTP_CODES
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _FATAL_HTTP_CODES
    return False


def _strip_json_fences(content: str) -> str:
    match = _JSON_FENCE_RE.match(content)
    return match.group(1).strip() if match else content.strip()


def _compute_content_hash(description: str | None) -> str:
    normalized = (description or "").strip().encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


class _RateLimiter:
    """Thread-safe minimum-interval request pacer shared across worker threads."""

    def __init__(self, min_interval_sec: float) -> None:
        self._min_interval = max(0.0, min_interval_sec)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self, stop_event: threading.Event | None) -> bool:
        if self._min_interval <= 0:
            return bool(stop_event is not None and stop_event.is_set())
        while True:
            with self._lock:
                now = time.monotonic()
                remaining = self._next_allowed - now
                if remaining <= 0:
                    self._next_allowed = now + self._min_interval
                    return bool(stop_event is not None and stop_event.is_set())
            if _sleep_with_stop(remaining, stop_event):
                return True


def _parse_seconds_token(raw: object) -> float | None:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        cleaned = raw.strip().rstrip("sS")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _find_retry_delay_in_obj(obj: object) -> float | None:
    if isinstance(obj, dict):
        if "retryDelay" in obj:
            parsed = _parse_seconds_token(obj["retryDelay"])
            if parsed is not None:
                return parsed
        for val in obj.values():
            found = _find_retry_delay_in_obj(val)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_retry_delay_in_obj(item)
            if found is not None:
                return found
    return None


def _extract_retry_delay_seconds(exc: BaseException) -> float | None:
    """Extract server-suggested retry delay (plus a 1s buffer) from 429/HTTP errors."""
    delay: float | None = None
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        retry_after = exc.response.headers.get("Retry-After")
        delay = _parse_seconds_token(retry_after)

    if delay is None and isinstance(exc, genai_errors.APIError):
        details = getattr(exc, "details", None)
        delay = _find_retry_delay_in_obj(details)

    if delay is None:
        text = str(exc)
        match = _RETRY_IN_RE.search(text) or _RETRY_DELAY_FIELD_RE.search(text)
        if match:
            delay = _parse_seconds_token(match.group(1))

    if delay is None or delay < 0:
        return None
    return min(delay + 1.0, _MAX_RETRY_DELAY_SEC)


def _retry_wait_seconds(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    if exc is not None:
        server_delay = _extract_retry_delay_seconds(exc)
        if server_delay is not None:
            logger.warning(
                "LLM API rate limited; waiting {:.1f}s before retry (attempt {})",
                server_delay,
                retry_state.attempt_number,
            )
            return server_delay
    return wait_exponential(multiplier=2, min=2, max=30)(retry_state)


def _build_retrying(max_attempts: int = 5) -> Retrying:
    return Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=_retry_wait_seconds,
        retry=retry_if_exception(_is_transient_error),
        sleep=time.sleep,
        reraise=True,
    )


class GeminiJobExtractor:
    """Structured extraction client backed by Google Gemini (`google-genai`)."""

    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash-lite") -> None:
        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)

    def extract(
        self,
        *,
        title: str,
        company: str,
        location: str,
        description: str,
    ) -> JobExtraction:
        prompt = build_extraction_user_prompt(
            title=title,
            company=company,
            location=location,
            description=description,
        )
        config = genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=JobExtraction,
        )

        for attempt in _build_retrying():
            with attempt:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, JobExtraction):
            return parsed
        if isinstance(parsed, dict):
            return JobExtraction.model_validate(parsed)
        text = getattr(response, "text", None) or ""
        return JobExtraction.model_validate_json(text)


class OpenAICompatibleJobExtractor:
    """Structured extraction client for OpenAI-compatible Chat Completions APIs."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_sec: float = 60.0,
        session: requests.Session | None = None,
    ) -> None:
        self.model_name = model_name
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout_sec = timeout_sec
        self._session = requests.Session() if session is None else session
        self._owns_session = session is None
        self._supports_json_schema = True
        self._schema_lock = threading.Lock()

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this extractor."""
        if self._owns_session:
            self._session.close()

    def _build_response_format(self, use_json_schema: bool) -> dict[str, Any]:
        if use_json_schema:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "job_extraction",
                    "strict": False,
                    "schema": JobExtraction.model_json_schema(),
                },
            }
        return {"type": "json_object"}

    def extract(
        self,
        *,
        title: str,
        company: str,
        location: str,
        description: str,
    ) -> JobExtraction:
        schema_json = json.dumps(JobExtraction.model_json_schema(), ensure_ascii=False)
        system_prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            "Respond ONLY with a valid JSON object strictly conforming to this JSON Schema:\n"
            f"{schema_json}"
        )
        user_prompt = build_extraction_user_prompt(
            title=title,
            company=company,
            location=location,
            description=description,
        )
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        with self._schema_lock:
            use_schema = self._supports_json_schema

        def _post(with_schema: bool) -> dict[str, Any]:
            payload = {
                "model": self.model_name,
                "temperature": 0.0,
                "response_format": self._build_response_format(with_schema),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            resp = self._session.post(
                self._endpoint,
                headers=headers,
                json=payload,
                timeout=self._timeout_sec,
            )
            if (
                with_schema
                and getattr(resp, "status_code", None) == 400
                and _SCHEMA_UNSUPPORTED_RE.search(str(getattr(resp, "text", "")))
            ):
                with self._schema_lock:
                    self._supports_json_schema = False
                logger.info(
                    "OpenAI-compatible endpoint rejected json_schema; falling back to json_object."
                )
                return _post(False)
            resp.raise_for_status()
            return resp.json()

        for attempt in _build_retrying():
            with attempt:
                body = _post(use_schema)

        content = body["choices"][0]["message"]["content"]
        return JobExtraction.model_validate_json(_strip_json_fences(content))


def build_extractor_client(settings: Settings | None = None) -> LLMExtractorClient:
    """Instantiate the configured LLM extraction provider, verifying required API keys."""
    cfg = get_settings() if settings is None else settings
    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key.strip():
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is missing. Set GEMINI_API_KEY in your .env file or "
                "environment before running 'loker-pulse extract'."
            )
        return GeminiJobExtractor(api_key=cfg.gemini_api_key, model_name=cfg.llm_model)

    if cfg.llm_provider == "openai":
        if not cfg.openai_api_key.strip():
            raise MissingAPIKeyError(
                "OPENAI_API_KEY is missing. Set OPENAI_API_KEY in your .env file or "
                "environment when LLM_PROVIDER=openai."
            )
        return OpenAICompatibleJobExtractor(
            api_key=cfg.openai_api_key,
            model_name=cfg.llm_model,
            base_url=cfg.openai_base_url,
        )

    raise ValueError(f"Unsupported LLM provider: {cfg.llm_provider}")


def _to_extracted_record(
    job_uid: str,
    extraction: JobExtraction,
    model_name: str,
    description_clean: str | None = None,
) -> dict[str, Any]:
    raw_dict = extraction.model_dump()
    canonical = canonicalize_extraction_fields(raw_dict)
    canonical["ats_keywords"] = canonical["ats_keywords"][:10]
    canonical["job_uid"] = job_uid
    canonical["llm_model"] = model_name
    canonical["prompt_version"] = PROMPT_VERSION
    canonical["content_hash"] = _compute_content_hash(description_clean)
    return canonical


def _sleep_with_stop(delay: float, stop_event: threading.Event | None) -> bool:
    """Sleep for ``delay`` seconds; return True if interrupted by ``stop_event``."""
    if stop_event is not None:
        return stop_event.wait(delay)
    time.sleep(delay)
    return False


def extract_pending_jobs(
    conn: duckdb.DuckDBPyConnection,
    *,
    limit: int | None = 100,
    batch_size: int = 10,
    extractor_client: LLMExtractorClient | None = None,
    settings: Settings | None = None,
    request_delay_sec: float | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    stop_event: threading.Event | None = None,
    include_non_swe: bool = False,
    max_attempts: int | None = None,
    max_workers: int | None = None,
    retry_failed: bool = False,
) -> dict[str, int]:
    """Extract structured attributes for clean jobs not yet in ``extracted_jobs``."""
    cfg = get_settings() if settings is None else settings
    owns_client = extractor_client is None
    client = build_extractor_client(cfg) if owns_client else extractor_client
    eff_batch_size = max(1, batch_size)
    eff_max_attempts = max(
        1,
        cfg.llm_max_extract_attempts if max_attempts is None else max_attempts,
    )
    eff_max_workers = max(
        1,
        cfg.llm_max_concurrency if max_workers is None else max_workers,
    )
    if request_delay_sec is not None:
        eff_delay = max(0.0, request_delay_sec)
    elif owns_client:
        eff_delay = cfg.llm_request_delay_sec
    else:
        eff_delay = 0.0

    try:
        if retry_failed:
            reset_count = reset_failed_extractions(conn, include_dead_letter=True)
            if reset_count:
                logger.info("Reset {} failed/dead-letter extraction rows for retry.", reset_count)

        relevance_clause = "" if include_non_swe else "AND COALESCE(c.is_swe_relevant, TRUE) = TRUE"
        sql = f"""
            SELECT
                c.job_uid,
                c.title,
                c.company_normalized,
                c.city_normalized,
                c.description_clean
            FROM clean_jobs c
            LEFT JOIN extraction_state s ON c.job_uid = s.job_uid
            WHERE COALESCE(c.is_duplicate, FALSE) = FALSE
              {relevance_clause}
              AND c.description_clean IS NOT NULL
              AND TRIM(c.description_clean) != ''
              AND c.job_uid NOT IN (SELECT job_uid FROM extracted_jobs)
              AND COALESCE(s.status, '') != 'dead_letter'
            ORDER BY
                COALESCE(s.attempts, 0) ASC,
                c.posted_at DESC NULLS LAST,
                c.job_uid ASC
        """
        params: list[Any] = []
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(limit)

        pending_rows = conn.execute(sql, params).fetchall()
        summary = {"pending": len(pending_rows), "extracted": 0, "failed": 0}
        if not pending_rows:
            logger.info("No pending clean_jobs rows found for extraction.")
            return summary

        total_pending = len(pending_rows)
        processed_so_far = 0
        cancelled = False
        dead_lettered = 0
        rate_limiter = _RateLimiter(eff_delay)

        def _flush_batch(records_to_upsert: list[dict[str, Any]]) -> None:
            if not records_to_upsert:
                return
            upsert_extracted_jobs(conn, records_to_upsert)
            clear_extraction_state(conn, [rec["job_uid"] for rec in records_to_upsert])
            logger.info(
                "Persisted extracted batch: batch_saved={}, total_extracted={}, "
                "failed={}, dead_lettered={}",
                len(records_to_upsert),
                summary["extracted"],
                summary["failed"],
                dead_lettered,
            )

        def _handle_failure(job_uid: str, exc: Exception) -> None:
            nonlocal dead_lettered
            status, attempts = record_extraction_failure(
                conn,
                job_uid,
                str(exc),
                max_attempts=eff_max_attempts,
                prompt_version=PROMPT_VERSION,
            )
            summary["failed"] += 1
            if status == "dead_letter":
                dead_lettered += 1
                logger.warning(
                    "Moved job_uid={} to dead_letter after {} attempts: {}",
                    job_uid,
                    attempts,
                    exc,
                )
            else:
                logger.error(
                    "Failed to extract job_uid={} (attempt {}/{}): {}",
                    job_uid,
                    attempts,
                    eff_max_attempts,
                    exc,
                )

        def _raise_if_fatal(exc: Exception) -> None:
            if _is_daily_quota_error(exc):
                raise QuotaExhaustedError(str(exc)) from exc
            if _is_fatal_api_error(exc):
                raise FatalExtractionError(str(exc)) from exc

        for start in range(0, total_pending, eff_batch_size):
            if cancelled or (stop_event is not None and stop_event.is_set()):
                logger.info(
                    "Extraction cancelled after {}/{} jobs.",
                    processed_so_far,
                    total_pending,
                )
                break

            batch = pending_rows[start : start + eff_batch_size]
            records_to_upsert: list[dict[str, Any]] = []

            if eff_max_workers == 1:
                for job_uid, title, company, city, description in batch:
                    if stop_event is not None and stop_event.is_set():
                        cancelled = True
                        break
                    if progress_callback is not None:
                        progress_callback(
                            processed_so_far,
                            total_pending,
                            f"Extracting {processed_so_far + 1}/{total_pending}: "
                            f"{title or job_uid}",
                        )
                    processed_so_far += 1
                    try:
                        extracted = client.extract(
                            title=title or "",
                            company=company or "",
                            location=city or "Indonesia",
                            description=description or "",
                        )
                        records_to_upsert.append(
                            _to_extracted_record(
                                job_uid, extracted, client.model_name, description
                            )
                        )
                        summary["extracted"] += 1
                    except Exception as exc:
                        if _is_fatal_api_error(exc):
                            _flush_batch(records_to_upsert)
                            _raise_if_fatal(exc)
                        _handle_failure(job_uid, exc)
                    if progress_callback is not None:
                        progress_callback(
                            processed_so_far,
                            total_pending,
                            f"Processed {processed_so_far}/{total_pending} jobs "
                            f"(extracted={summary['extracted']}, failed={summary['failed']})",
                        )
                    if eff_delay > 0 and processed_so_far < total_pending:
                        if _sleep_with_stop(eff_delay, stop_event):
                            cancelled = True
                            break
            else:
                def _call_one(
                    row: tuple[Any, Any, Any, Any, Any],
                ) -> tuple[str, str | None, JobExtraction | None, Exception | None]:
                    r_uid, r_title, r_company, r_city, r_desc = row
                    if rate_limiter.wait(stop_event):
                        return (r_uid, r_desc, None, None)
                    try:
                        result = client.extract(
                            title=r_title or "",
                            company=r_company or "",
                            location=r_city or "Indonesia",
                            description=r_desc or "",
                        )
                        return (r_uid, r_desc, result, None)
                    except Exception as call_exc:
                        return (r_uid, r_desc, None, call_exc)

                with ThreadPoolExecutor(max_workers=eff_max_workers) as pool:
                    futures = [pool.submit(_call_one, row) for row in batch]
                    fatal_exc: Exception | None = None
                    for future in as_completed(futures):
                        job_uid, description, extracted, exc = future.result()
                        if extracted is None and exc is None:
                            cancelled = True
                            continue
                        processed_so_far += 1
                        if exc is not None:
                            if _is_fatal_api_error(exc):
                                fatal_exc = exc
                                if stop_event is not None:
                                    stop_event.set()
                            else:
                                _handle_failure(job_uid, exc)
                        elif extracted is not None:
                            records_to_upsert.append(
                                _to_extracted_record(
                                    job_uid, extracted, client.model_name, description
                                )
                            )
                            summary["extracted"] += 1
                        if progress_callback is not None:
                            progress_callback(
                                processed_so_far,
                                total_pending,
                                f"Processed {processed_so_far}/{total_pending} jobs "
                                f"(extracted={summary['extracted']}, failed={summary['failed']})",
                            )
                    if fatal_exc is not None:
                        _flush_batch(records_to_upsert)
                        _raise_if_fatal(fatal_exc)

            _flush_batch(records_to_upsert)

        return summary
    finally:
        if owns_client and hasattr(client, "close"):
            client.close()
