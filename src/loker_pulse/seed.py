"""Synthetic Indonesian software engineering job generator for instant demo mode."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import duckdb
from loguru import logger

from loker_pulse.db import (
    compute_job_uid,
    upsert_clean_jobs,
    upsert_extracted_jobs,
    upsert_raw_jobs,
)
from loker_pulse.processing.canonicalizer import canonicalize_extraction_fields
from loker_pulse.processing.deduplicator import (
    clean_text,
    normalize_city,
    normalize_company_name,
)
from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly


@dataclass(frozen=True)
class _RoleArchetype:
    role_category: str
    search_term: str
    titles: tuple[str, ...]
    languages: tuple[tuple[str, ...], ...]
    frameworks: tuple[tuple[str, ...], ...]
    databases: tuple[tuple[str, ...], ...]
    cloud_devops: tuple[tuple[str, ...], ...]
    architecture: tuple[str, ...]


_ARCHETYPES: tuple[_RoleArchetype, ...] = (
    _RoleArchetype(
        role_category="Backend",
        search_term="Backend Developer",
        titles=("Backend Engineer", "Backend Developer", "Software Engineer - Backend"),
        languages=(("Go", "SQL"), ("Python", "SQL"), ("Java", "SQL"), ("TypeScript", "SQL")),
        frameworks=(("Gin", "gRPC"), ("FastAPI",), ("Spring Boot",), ("NestJS", "Express.js")),
        databases=(("PostgreSQL", "Redis"), ("MySQL", "Redis"), ("PostgreSQL", "MongoDB")),
        cloud_devops=(
            ("Docker", "Kubernetes", "AWS"),
            ("Docker", "GCP", "CI/CD"),
            ("Kubernetes", "Apache Kafka", "Docker"),
        ),
        architecture=(
            "Microservices",
            "REST API",
            "Distributed Systems",
            "Event-Driven Architecture",
        ),
    ),
    _RoleArchetype(
        role_category="Full Stack",
        search_term="Full Stack Developer",
        titles=("Full Stack Engineer", "Full Stack Developer", "Software Engineer (Fullstack)"),
        languages=(
            ("TypeScript", "JavaScript", "SQL"),
            ("Go", "TypeScript"),
            ("Python", "TypeScript"),
        ),
        frameworks=(
            ("React", "Next.js", "Node.js"),
            ("React", "NestJS", "Tailwind CSS"),
            ("Vue.js", "Laravel"),
        ),
        databases=(("PostgreSQL", "Redis"), ("MySQL", "MongoDB"), ("PostgreSQL", "Supabase")),
        cloud_devops=(("Docker", "AWS", "GitHub Actions"), ("Docker", "GCP", "CI/CD")),
        architecture=("REST API", "Clean Architecture", "GraphQL", "Microservices"),
    ),
    _RoleArchetype(
        role_category="Frontend",
        search_term="Frontend Developer",
        titles=("Frontend Engineer", "Frontend Developer", "UI Software Engineer"),
        languages=(("TypeScript", "JavaScript", "HTML", "CSS"), ("JavaScript", "TypeScript")),
        frameworks=(("React", "Next.js", "Tailwind CSS"), ("Vue.js", "Nuxt.js", "Tailwind CSS")),
        databases=(("Redis",), ()),
        cloud_devops=(("GitHub Actions", "Docker"), ("AWS", "CI/CD")),
        architecture=("REST API", "GraphQL", "Test-Driven Development"),
    ),
    _RoleArchetype(
        role_category="Mobile",
        search_term="Mobile Developer",
        titles=("Mobile Engineer", "Flutter Developer", "Android/iOS Engineer"),
        languages=(("Dart",), ("Kotlin", "Java"), ("Swift",), ("TypeScript",)),
        frameworks=(("Flutter",), ("Jetpack Compose",), ("SwiftUI",), ("React Native",)),
        databases=(("SQLite", "Firebase"), ("Firestore",)),
        cloud_devops=(("CI/CD", "GitHub Actions"), ("GCP", "Docker")),
        architecture=("Clean Architecture", "REST API", "GraphQL"),
    ),
    _RoleArchetype(
        role_category="DevOps/Cloud",
        search_term="DevOps Engineer",
        titles=("DevOps Engineer", "Site Reliability Engineer", "Cloud Platform Engineer"),
        languages=(("Python", "Bash", "Go"), ("Bash", "Python")),
        frameworks=((), ("FastAPI",)),
        databases=(("PostgreSQL", "Redis"), ("Elasticsearch",)),
        cloud_devops=(
            ("Kubernetes", "Docker", "Terraform", "AWS", "GitHub Actions"),
            ("Kubernetes", "GCP", "Terraform", "Prometheus", "Grafana"),
        ),
        architecture=("Distributed Systems", "System Design", "CI/CD"),
    ),
    _RoleArchetype(
        role_category="AI/Data",
        search_term="Software Engineer",
        titles=("AI Engineer", "Data Engineer", "ML Software Engineer"),
        languages=(("Python", "SQL"), ("Python", "Go", "SQL")),
        frameworks=(("FastAPI", "LangChain", "PyTorch"), ("Pandas", "FastAPI")),
        databases=(("PostgreSQL", "BigQuery"), ("ClickHouse", "DuckDB", "Redis")),
        cloud_devops=(("Docker", "GCP", "Kubernetes"), ("AWS", "Docker", "GitHub Actions")),
        architecture=("Distributed Systems", "REST API", "Event-Driven Architecture"),
    ),
    _RoleArchetype(
        role_category="QA/Test",
        search_term="Software Engineer",
        titles=("QA Automation Engineer", "SDET", "Quality Engineer"),
        languages=(("Python", "TypeScript"), ("JavaScript", "Java")),
        frameworks=(("React", "Node.js"), ("Spring Boot",)),
        databases=(("PostgreSQL", "MySQL"), ("MongoDB",)),
        cloud_devops=(("GitHub Actions", "Docker", "CI/CD"), ("Jenkins", "Docker")),
        architecture=("Test-Driven Development", "REST API"),
    ),
)

_COMPANIES: tuple[str, ...] = (
    "PT GoTo Gojek Tokopedia Tbk",
    "PT Bank Jago Tbk",
    "Shopee Indonesia",
    "Traveloka Indonesia",
    "PT Xendit Indonesia",
    "PT Bibit Tumbuh Bersama",
    "PT Ruangguru Indonesia",
    "PT Kredivo Finance Indonesia",
    "PT Halodoc Teknologi Indonesia",
    "PT Mekari Teknologi",
    "PT DANA Indonesia",
    "PT Vidio Dot Com",
    "PT FlipTech Lentera Inspirasi Pertiwi",
    "PT Blibli Niaga Global Tbk",
    "PT Bukalapak.com Tbk",
    "PT Amartha Mikro Fintek",
)

_LOCATIONS: tuple[str, ...] = (
    "Jakarta Selatan, DKI Jakarta",
    "Central Jakarta, DKI Jakarta",
    "South Jakarta, Indonesia",
    "Kota Bandung, Jawa Barat",
    "Surabaya, East Java",
    "Sleman, DI Yogyakarta",
    "Denpasar, Bali",
    "Tangerang Selatan, Banten",
    "Remote, Indonesia",
)

_SOURCES: tuple[str, ...] = ("linkedin", "indeed", "seek")

_SENIORITIES: tuple[tuple[str, int | None, tuple[int, int]], ...] = (
    ("Intern", 0, (4_000_000, 6_500_000)),
    ("Junior", 1, (7_500_000, 12_500_000)),
    ("Mid", 3, (14_000_000, 24_000_000)),
    ("Senior", 5, (25_000_000, 42_000_000)),
    ("Lead/Staff", 8, (40_000_000, 68_000_000)),
)

_WORK_MODES: tuple[str, ...] = ("Hybrid", "Remote", "Onsite", "Hybrid", "Remote")
_ENGLISH_LEVELS: tuple[str, ...] = ("Required", "Plus", "Not Mentioned")
_AI_TOOLS: tuple[str, ...] = ("GitHub Copilot", "Cursor", "Claude Code", "ChatGPT", "Gemini")
_SOFT_SKILLS: tuple[str, ...] = (
    "Communication",
    "Teamwork",
    "Problem Solving",
    "Leadership",
    "Critical Thinking",
    "Adaptability",
    "Agile",
)


def _format_title_prefix(seniority: str, base_title: str) -> str:
    if seniority in ("Mid", "Unspecified"):
        return base_title
    if seniority == "Lead/Staff":
        return f"Lead {base_title}"
    return f"{seniority} {base_title}"


def seed_demo_data(
    conn: duckdb.DuckDBPyConnection,
    *,
    count: int = 150,
    random_seed: int = 42,
    base_date: date | None = None,
) -> dict[str, int]:
    """Populate realistic synthetic Indonesian SWE jobs across raw, clean, and extracted tables."""
    if count <= 0:
        return {"seeded_count": 0, "raw_inserted": 0, "raw_skipped": 0}

    rng = random.Random(random_seed)
    ref_date = base_date or date(2026, 12, 18)

    raw_records: list[dict[str, Any]] = []
    clean_records: list[dict[str, Any]] = []
    extracted_records: list[dict[str, Any]] = []

    for idx in range(count):
        archetype = rng.choice(_ARCHETYPES)
        company = rng.choice(_COMPANIES)
        location = rng.choice(_LOCATIONS)
        source = rng.choice(_SOURCES)
        seniority, base_years, (sal_low_floor, sal_high_ceil) = rng.choice(_SENIORITIES)
        work_mode = "Remote" if "Remote" in location else rng.choice(_WORK_MODES)
        english_prof = rng.choice(_ENGLISH_LEVELS)
        degree_req = rng.random() < 0.65

        base_title = rng.choice(archetype.titles)
        title = _format_title_prefix(seniority, base_title)

        langs = list(rng.choice(archetype.languages))
        frameworks = list(rng.choice(archetype.frameworks))
        dbs = list(rng.choice(archetype.databases))
        cloud = list(rng.choice(archetype.cloud_devops))
        arch = rng.sample(
            archetype.architecture,
            k=min(2, len(archetype.architecture)),
        )
        ai_tools = (
            rng.sample(_AI_TOOLS, k=rng.randint(1, 2)) if rng.random() < 0.45 else []
        )
        soft_skills = rng.sample(_SOFT_SKILLS, k=rng.randint(2, 4))

        include_salary = rng.random() < 0.68
        if include_salary:
            step_low = rng.randint(0, 4) * 1_000_000
            min_amt = float(min(sal_low_floor + step_low, sal_high_ceil - 2_000_000))
            max_amt = float(min(min_amt + rng.randint(3, 12) * 1_000_000, sal_high_ceil))
            salary_raw = f"Rp {int(min_amt):,} - Rp {int(max_amt):,}".replace(",", ".")
            currency = "IDR"
            interval = "monthly"
        else:
            min_amt = None
            max_amt = None
            salary_raw = None
            currency = None
            interval = None

        posted_at = ref_date - timedelta(days=rng.randint(0, 29))
        source_job_id = f"demo-{random_seed}-{idx:04d}"
        url = f"https://demo.lokerpulse.local/{source}/jobs/{source_job_id}"
        job_uid = compute_job_uid(source=source, source_job_id=source_job_id, url=url)

        tech_stack_str = ", ".join([*langs, *frameworks, *dbs, *cloud])
        bilingual_intro = (
            f"Kami mencari {title} di {company} ({work_mode}) untuk membangun sistem skala besar."
            if idx % 3 == 0
            else f"{company} is hiring a {title} ({work_mode}) to scale core engineering systems."
        )
        description_raw = (
            f"{bilingual_intro} Tech stack: {tech_stack_str}. "
            f"Architecture: {', '.join(arch)}. "
            f"Soft skills: {', '.join(soft_skills)}."
        )

        raw_record = {
            "job_uid": job_uid,
            "source": source,
            "source_job_id": source_job_id,
            "search_term": archetype.search_term,
            "url": url,
            "title": title,
            "company": company,
            "location": location,
            "salary_raw": salary_raw,
            "min_amount": min_amt,
            "max_amount": max_amt,
            "currency": currency,
            "interval": interval,
            "posted_at": posted_at,
            "description_raw": description_raw,
        }
        raw_records.append(raw_record)

        sal_min_idr, sal_max_idr = parse_salary_to_idr_monthly(
            salary_raw=salary_raw,
            min_amount=min_amt,
            max_amount=max_amt,
            currency=currency,
            interval=interval,
        )
        clean_records.append(
            {
                "job_uid": job_uid,
                "source": source,
                "url": url,
                "title": clean_text(title),
                "company_normalized": normalize_company_name(company),
                "city_normalized": normalize_city(location),
                "salary_min_idr_mo": sal_min_idr,
                "salary_max_idr_mo": sal_max_idr,
                "posted_at": posted_at,
                "description_clean": clean_text(description_raw),
                "is_duplicate": False,
            }
        )

        ats_pool = [*langs, *frameworks, *dbs, *cloud, *arch]
        extracted_payload = canonicalize_extraction_fields(
            {
                "programming_languages": langs,
                "frameworks_libraries": frameworks,
                "databases": dbs,
                "cloud_devops_tools": cloud,
                "architecture_concepts": arch,
                "ai_dev_tools": ai_tools,
                "soft_skills": soft_skills,
                "ats_keywords": ats_pool[:10],
            }
        )
        extracted_payload.update(
            {
                "job_uid": job_uid,
                "role_category": archetype.role_category,
                "seniority": seniority,
                "min_years_exp": base_years,
                "work_mode": work_mode,
                "english_proficiency": english_prof,
                "degree_required": degree_req,
                "llm_model": "synthetic-demo-v1",
            }
        )
        extracted_records.append(extracted_payload)

    raw_inserted, raw_skipped = upsert_raw_jobs(conn, raw_records)
    upsert_clean_jobs(conn, clean_records)
    upsert_extracted_jobs(conn, extracted_records)

    logger.info(
        "Seeded {} demo jobs (raw_inserted={}, raw_skipped={})",
        count,
        raw_inserted,
        raw_skipped,
    )
    return {
        "seeded_count": count,
        "raw_inserted": raw_inserted,
        "raw_skipped": raw_skipped,
    }
