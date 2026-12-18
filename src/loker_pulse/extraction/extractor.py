"""LLM structured job extraction clients and idempotent DuckDB batch runner."""

from __future__ import annotations

import json
from typing import Any, Protocol

import duckdb
import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from loguru import logger
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from loker_pulse.config import Settings, get_settings
from loker_pulse.db import upsert_extracted_jobs
from loker_pulse.extraction.prompts import SYSTEM_PROMPT, build_extraction_user_prompt
from loker_pulse.extraction.schemas import JobExtraction
from loker_pulse.processing.canonicalizer import canonicalize_extraction_fields

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_FATAL_HTTP_CODES = frozenset({400, 401, 403, 404})


class MissingAPIKeyError(RuntimeError):
    """Raised when the configured LLM provider lacks a required API key."""


class FatalExtractionError(RuntimeError):
    """Raised on non-retryable configuration/model/auth errors from the LLM API."""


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


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in _TRANSIENT_HTTP_CODES
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code in _TRANSIENT_HTTP_CODES or code is None
    return False


def _is_fatal_api_error(exc: BaseException) -> bool:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in _FATAL_HTTP_CODES
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in _FATAL_HTTP_CODES
    return False


def _build_retrying(max_attempts: int = 4) -> Retrying:
    return Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        retry=retry_if_exception(_is_transient_error),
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
    ) -> None:
        self.model_name = model_name
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout_sec = timeout_sec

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
        payload = {
            "model": self.model_name,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        for attempt in _build_retrying():
            with attempt:
                resp = requests.post(
                    self._endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self._timeout_sec,
                )
                resp.raise_for_status()
                body = resp.json()

        content = body["choices"][0]["message"]["content"]
        return JobExtraction.model_validate_json(content)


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
) -> dict[str, Any]:
    raw_dict = extraction.model_dump()
    canonical = canonicalize_extraction_fields(raw_dict)
    canonical["ats_keywords"] = canonical["ats_keywords"][:10]
    canonical["job_uid"] = job_uid
    canonical["llm_model"] = model_name
    return canonical


def extract_pending_jobs(
    conn: duckdb.DuckDBPyConnection,
    *,
    limit: int | None = 100,
    batch_size: int = 10,
    extractor_client: LLMExtractorClient | None = None,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Extract structured attributes for clean jobs not yet in ``extracted_jobs``."""
    client = build_extractor_client(settings) if extractor_client is None else extractor_client
    eff_batch_size = max(1, batch_size)

    sql = """
        SELECT
            c.job_uid,
            c.title,
            c.company_normalized,
            c.city_normalized,
            c.description_clean
        FROM clean_jobs c
        WHERE COALESCE(c.is_duplicate, FALSE) = FALSE
          AND c.description_clean IS NOT NULL
          AND TRIM(c.description_clean) != ''
          AND c.job_uid NOT IN (SELECT job_uid FROM extracted_jobs)
        ORDER BY c.posted_at DESC NULLS LAST, c.job_uid ASC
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

    for start in range(0, len(pending_rows), eff_batch_size):
        batch = pending_rows[start : start + eff_batch_size]
        records_to_upsert: list[dict[str, Any]] = []
        for job_uid, title, company, city, description in batch:
            try:
                extracted = client.extract(
                    title=title or "",
                    company=company or "",
                    location=city or "Indonesia",
                    description=description or "",
                )
                records_to_upsert.append(
                    _to_extracted_record(job_uid, extracted, client.model_name)
                )
                summary["extracted"] += 1
            except Exception as exc:
                if _is_fatal_api_error(exc):
                    raise FatalExtractionError(str(exc)) from exc
                summary["failed"] += 1
                logger.error("Failed to extract job_uid={}: {}", job_uid, exc)

        if records_to_upsert:
            upsert_extracted_jobs(conn, records_to_upsert)
            logger.info(
                "Persisted extracted batch: batch_saved={}, total_extracted={}, failed={}",
                len(records_to_upsert),
                summary["extracted"],
                summary["failed"],
            )

    return summary
