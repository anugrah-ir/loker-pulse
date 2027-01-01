"""Tests for resume skill extraction and market gap analysis."""

from __future__ import annotations

from datetime import date

import pytest


def test_extract_skills_from_text_handles_aliases_and_ambiguous_short_tokens() -> None:
    """Resume text extractor should canonicalize aliases and avoid matching prose 'go'."""
    from loker_pulse.analytics.resume import extract_skills_from_text

    resume = (
        "I want to go further in my career. Built services in Golang, PostgreSQL, "
        "ReactJS, k8s, C++, .NET, and Docker with strong CI/CD."
    )
    found = extract_skills_from_text(
        resume,
        known_skills=["Go", "PostgreSQL", "React", "Kubernetes", "C++", ".NET", "Docker", "CI/CD"],
    )
    assert found == ["Go", "PostgreSQL", "React", "Kubernetes", "C++", ".NET", "Docker", "CI/CD"]

    prose_only = "Looking to go beyond expectations and c things clearly with r team."
    assert extract_skills_from_text(prose_only, known_skills=["Go", "C", "R"]) == []


def test_extract_text_from_upload_supports_md_txt_and_guards_pdf() -> None:
    """Markdown and plain text uploads decode cleanly; missing pypdf raises helpful ValueError."""
    from loker_pulse.analytics.resume import extract_text_from_upload

    assert extract_text_from_upload("cv.md", b"# Resume\nPython & Go") == "# Resume\nPython & Go"
    assert extract_text_from_upload("cv.txt", b"React, TypeScript") == "React, TypeScript"

    with pytest.raises(ValueError, match="pypdf"):
        extract_text_from_upload("cv.pdf", b"%PDF-1.4 dummy")

    with pytest.raises(ValueError, match="Unsupported"):
        extract_text_from_upload("cv.exe", b"nope")


def test_analyze_resume_gap_scores_jobs_and_computes_missing_skill_lift() -> None:
    """Gap analyzer should rank matching jobs, missing skills, ATS keywords, and salary lift."""
    from loker_pulse.analytics.resume import analyze_resume_gap
    from loker_pulse.db import get_connection, init_db, upsert_clean_jobs, upsert_extracted_jobs

    clean_rows = [
        {
            "job_uid": "j1",
            "source": "indeed",
            "url": "https://example.com/1",
            "title": "Senior Backend Engineer",
            "company_normalized": "fintech",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 25_000_000,
            "salary_max_idr_mo": 35_000_000,
            "posted_at": date(2026, 12, 10),
            "description_clean": "Go PostgreSQL Kubernetes Docker.",
            "is_duplicate": False,
        },
        {
            "job_uid": "j2",
            "source": "indeed",
            "url": "https://example.com/2",
            "title": "Backend Developer",
            "company_normalized": "startup",
            "city_normalized": "Jakarta",
            "salary_min_idr_mo": 12_000_000,
            "salary_max_idr_mo": 18_000_000,
            "posted_at": date(2026, 12, 11),
            "description_clean": "Go PostgreSQL.",
            "is_duplicate": False,
        },
        {
            "job_uid": "j3",
            "source": "seek",
            "url": "https://example.com/3",
            "title": "Platform Engineer",
            "company_normalized": "cloud",
            "city_normalized": "Bandung",
            "salary_min_idr_mo": 25_000_000,
            "salary_max_idr_mo": 35_000_000,
            "posted_at": date(2026, 12, 12),
            "description_clean": "Go Kubernetes Terraform.",
            "is_duplicate": False,
        },
    ]
    extracted_rows = [
        {
            "job_uid": "j1",
            "role_category": "Backend",
            "seniority": "Senior",
            "work_mode": "Hybrid",
            "programming_languages": ["Go"],
            "databases": ["PostgreSQL"],
            "cloud_devops_tools": ["Kubernetes", "Docker"],
            "ats_keywords": ["Go", "Kubernetes", "Microservices"],
            "english_proficiency": "Required",
        },
        {
            "job_uid": "j2",
            "role_category": "Backend",
            "seniority": "Mid",
            "work_mode": "Onsite",
            "programming_languages": ["Go"],
            "databases": ["PostgreSQL"],
            "cloud_devops_tools": [],
            "ats_keywords": ["Go", "PostgreSQL"],
            "english_proficiency": "Plus",
        },
        {
            "job_uid": "j3",
            "role_category": "DevOps/Cloud",
            "seniority": "Senior",
            "work_mode": "Remote",
            "programming_languages": ["Go"],
            "databases": [],
            "cloud_devops_tools": ["Kubernetes", "Terraform"],
            "ats_keywords": ["Kubernetes", "Terraform"],
            "english_proficiency": "Required",
        },
    ]

    with get_connection(":memory:") as conn:
        init_db(conn)
        upsert_clean_jobs(conn, clean_rows)
        upsert_extracted_jobs(conn, extracted_rows)

        report = analyze_resume_gap(conn, ["Go", "PostgreSQL"], top_missing=10, top_jobs=10)

    assert report["matched_job_count"] == 3
    assert report["avg_skill_coverage_pct"] > 0
    # j2 matches 2/2 = 100%, should rank first
    top_job = report["matched_jobs"].iloc[0]
    assert top_job["title"] == "Backend Developer"
    assert top_job["match_score_pct"] == pytest.approx(100.0)

    missing_df = report["missing_skills"]
    assert missing_df.iloc[0]["skill"] == "Kubernetes"
    assert missing_df.iloc[0]["job_count"] == 2
    # Kubernetes jobs midpoint = 30M; overall median midpoint = 30M (15M, 30M, 30M) => lift = 0
    assert missing_df.iloc[0]["median_salary_with_idr"] == 30_000_000
    assert missing_df.iloc[0]["salary_lift_idr"] == 0

    ats_df = report["missing_ats_keywords"]
    assert "Kubernetes" in ats_df["skill"].tolist()
