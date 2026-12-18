"""Tests for LLM extraction schemas, prompts, canonicalization, and batch idempotency."""

from datetime import date

import pytest
from pydantic import ValidationError


def test_job_extraction_schema_validation() -> None:
    """JobExtraction should validate literals, bounds, and defaults strictly."""
    from loker_pulse.extraction.schemas import JobExtraction

    valid = JobExtraction(
        role_category="Backend",
        seniority="Mid",
        min_years_exp=3,
        work_mode="Hybrid",
        programming_languages=["golang", "sql"],
        english_proficiency="Plus",
        degree_required=True,
    )
    assert valid.role_category == "Backend"
    assert valid.ai_dev_tools == []

    with pytest.raises(ValidationError):
        JobExtraction(
            role_category="InvalidRole",  # type: ignore[arg-type]
            seniority="Mid",
            min_years_exp=3,
            work_mode="Hybrid",
            english_proficiency="Plus",
        )

    with pytest.raises(ValidationError):
        JobExtraction(
            role_category="Backend",
            seniority="Mid",
            min_years_exp=25,
            work_mode="Hybrid",
            english_proficiency="Plus",
        )


def test_prompts_mention_bilingual_and_ats_constraints() -> None:
    """Prompt templates should cover Indonesian/English handling and ATS keyword cap."""
    from loker_pulse.extraction.prompts import SYSTEM_PROMPT, build_extraction_user_prompt

    assert "Indonesian" in SYSTEM_PROMPT
    assert "English" in SYSTEM_PROMPT
    assert "10" in SYSTEM_PROMPT

    user_prompt = build_extraction_user_prompt(
        title="Backend Engineer",
        company="PT Nusantara",
        location="Jakarta",
        description="Dicari engineer Go dan PostgreSQL dengan komunikasi yang baik.",
    )
    assert "Backend Engineer" in user_prompt
    assert "PT Nusantara" in user_prompt
    assert "Dicari engineer Go" in user_prompt


def test_missing_api_key_raises_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building extractor client without API key should raise MissingAPIKeyError."""
    from loker_pulse.config import Settings
    from loker_pulse.extraction.extractor import MissingAPIKeyError, build_extractor_client

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="")
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        build_extractor_client(settings)

    settings_openai = Settings(_env_file=None, llm_provider="openai", openai_api_key="")
    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        build_extractor_client(settings_openai)


def test_extract_pending_jobs_is_idempotent_and_canonicalizes() -> None:
    """Extraction should process only unextracted clean jobs, canonicalize, and respect limit."""
    from loker_pulse.db import (
        get_connection,
        init_db,
        upsert_clean_jobs,
    )
    from loker_pulse.extraction.extractor import extract_pending_jobs
    from loker_pulse.extraction.schemas import JobExtraction

    class FakeExtractor:
        model_name = "gemini-3.5-flash-lite"

        def __init__(self) -> None:
            self.seen_titles: list[str] = []

        def extract(
            self,
            *,
            title: str,
            company: str,
            location: str,
            description: str,
        ) -> JobExtraction:
            self.seen_titles.append(title)
            if "FAIL_ME" in description:
                raise RuntimeError("Transient extraction failure")
            return JobExtraction(
                role_category="Backend",
                seniority="Mid",
                min_years_exp=2,
                work_mode="Hybrid",
                programming_languages=["golang", "ts"],
                frameworks_libraries=["gin", "nodejs"],
                databases=["postgres", "redis"],
                cloud_devops_tools=["k8s", "amazon web services"],
                architecture_concepts=["microservices"],
                ai_dev_tools=["copilot"],
                soft_skills=["good communication", "team player"],
                ats_keywords=[f"kw{i}" for i in range(12)],
                english_proficiency="Plus",
                degree_required=False,
            )

    clean_rows = [
        {
            "job_uid": "job-1",
            "source": "linkedin",
            "url": "https://example.com/1",
            "title": "Backend Engineer",
            "company_normalized": "acme",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 15_000_000,
            "salary_max_idr_mo": 20_000_000,
            "posted_at": date(2026, 12, 12),
            "description_clean": "Go, PostgreSQL, Kubernetes.",
            "is_duplicate": False,
        },
        {
            "job_uid": "job-2",
            "source": "indeed",
            "url": "https://example.com/2",
            "title": "Failing Job",
            "company_normalized": "beta",
            "city_normalized": "Bandung",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 11),
            "description_clean": "FAIL_ME description",
            "is_duplicate": False,
        },
        {
            "job_uid": "job-3",
            "source": "seek",
            "url": "https://example.com/3",
            "title": "Third Job",
            "company_normalized": "gamma",
            "city_normalized": "Remote",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Node.js and TypeScript role.",
            "is_duplicate": False,
        },
    ]

    extractor = FakeExtractor()
    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(conn, clean_rows)

        # First run with limit=2 should attempt job-1 and job-2 (ordered by job_uid)
        summary1 = extract_pending_jobs(
            conn,
            limit=2,
            batch_size=1,
            extractor_client=extractor,
        )
        assert summary1 == {"pending": 2, "extracted": 1, "failed": 1}

        row1 = conn.execute(
            "SELECT programming_languages, cloud_devops_tools, soft_skills, ats_keywords "
            "FROM extracted_jobs WHERE job_uid = 'job-1'"
        ).fetchone()
        assert row1[0] == ["Go", "TypeScript"]
        assert row1[1] == ["Kubernetes", "AWS"]
        assert row1[2] == ["Communication", "Teamwork"]
        assert len(row1[3]) == 10

        # Second run should NOT re-extract job-1; it should retry job-2 and pick up job-3
        extractor.seen_titles.clear()
        summary2 = extract_pending_jobs(
            conn,
            limit=10,
            batch_size=2,
            extractor_client=extractor,
        )
        assert "Backend Engineer" not in extractor.seen_titles
        assert summary2 == {"pending": 2, "extracted": 1, "failed": 1}
        assert conn.execute("SELECT COUNT(*) FROM extracted_jobs").fetchone()[0] == 2


def test_gemini_and_openai_clients_parse_structured_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GeminiJobExtractor and OpenAICompatibleJobExtractor should validate structured JSON."""
    from types import SimpleNamespace

    from loker_pulse.extraction.extractor import (
        GeminiJobExtractor,
        OpenAICompatibleJobExtractor,
    )
    from loker_pulse.extraction.schemas import JobExtraction

    sample_json = JobExtraction(
        role_category="Full Stack",
        seniority="Mid",
        min_years_exp=3,
        work_mode="Hybrid",
        programming_languages=["TypeScript"],
        english_proficiency="Plus",
    ).model_dump_json()

    class FakeGeminiModels:
        def generate_content(self, **kwargs: object) -> object:
            assert kwargs["model"] == "gemini-3.5-flash-lite"
            return SimpleNamespace(parsed=None, text=sample_json)

    class FakeGenaiClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == "gem-key"
            self.models = FakeGeminiModels()

    monkeypatch.setattr("loker_pulse.extraction.extractor.genai.Client", FakeGenaiClient)
    gem = GeminiJobExtractor(api_key="gem-key", model_name="gemini-3.5-flash-lite")
    res_gem = gem.extract(title="FS Dev", company="Acme", location="Jakarta", description="TS")
    assert res_gem.role_category == "Full Stack"
    assert res_gem.programming_languages == ["TypeScript"]

    def fake_post(url: str, **kwargs: object) -> object:
        assert url == "https://api.example.com/v1/chat/completions"
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": sample_json}}]},
        )

    monkeypatch.setattr("loker_pulse.extraction.extractor.requests.post", fake_post)
    oa = OpenAICompatibleJobExtractor(
        api_key="oa-key",
        model_name="gpt-4o-mini",
        base_url="https://api.example.com/v1/",
    )
    res_oa = oa.extract(title="FS Dev", company="Acme", location="Jakarta", description="TS")
    assert res_oa.work_mode == "Hybrid"


def test_fatal_api_error_aborts_batch_immediately() -> None:
    """Fatal 404/401/403 API errors should abort immediately instead of retrying every row."""
    from google.genai import errors as genai_errors

    from loker_pulse.db import get_connection, init_db, upsert_clean_jobs
    from loker_pulse.extraction.extractor import FatalExtractionError, extract_pending_jobs

    class NotFoundExtractor:
        model_name = "gemini-2.5-flash"

        def __init__(self) -> None:
            self.calls = 0

        def extract(self, **kwargs: object):
            self.calls += 1
            raise genai_errors.ClientError(
                404,
                {"error": {"code": 404, "message": "Model not found"}},
                None,
            )

    rows = [
        {
            "job_uid": f"job-{i}",
            "source": "indeed",
            "url": f"https://example.com/{i}",
            "title": "Engineer",
            "company_normalized": "acme",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": None,
            "salary_max_idr_mo": None,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Go and PostgreSQL",
            "is_duplicate": False,
        }
        for i in range(5)
    ]

    extractor = NotFoundExtractor()
    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(conn, rows)
        with pytest.raises(FatalExtractionError, match="404"):
            extract_pending_jobs(conn, limit=5, batch_size=2, extractor_client=extractor)
    assert extractor.calls == 1

