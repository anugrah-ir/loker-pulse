"""Tests for deterministic skill canonicalization and list deduplication."""

import pytest


@pytest.mark.parametrize(
    ("raw_skill", "expected"),
    [
        ("golang", "Go"),
        ("JS", "JavaScript"),
        ("ts", "TypeScript"),
        ("py", "Python"),
        ("csharp", "C#"),
        ("cpp", "C++"),
        ("ReactJS", "React"),
        ("react.js", "React"),
        ("nextjs", "Next.js"),
        ("vuejs", "Vue.js"),
        ("nodejs", "Node.js"),
        ("node", "Node.js"),
        ("expressjs", "Express.js"),
        ("nestjs", "NestJS"),
        ("springboot", "Spring Boot"),
        (".net core", ".NET"),
        ("asp.net", ".NET"),
        ("tailwindcss", "Tailwind CSS"),
        ("postgres", "PostgreSQL"),
        ("psql", "PostgreSQL"),
        ("mongo", "MongoDB"),
        ("mssql", "SQL Server"),
        ("sql server", "SQL Server"),
        ("elastic", "Elasticsearch"),
        ("k8s", "Kubernetes"),
        ("amazon web services", "AWS"),
        ("google cloud platform", "GCP"),
        ("cicd", "CI/CD"),
        ("github actions", "GitHub Actions"),
        ("good communication", "Communication"),
        ("problem-solving", "Problem Solving"),
        ("team player", "Teamwork"),
        ("collaboration", "Teamwork"),
        ("ms-sql server", "SQL Server"),
        ("amazon redshift", "Redshift"),
        ("microsoft dataverse", "Dataverse"),
        ("elk", "Elasticsearch"),
        ("gitlab", "GitLab"),
        ("s3", "AWS S3"),
        ("dbt", "dbt"),
        ("k6", "k6"),
        ("deck.gl", "deck.gl"),
        ("jwt", "JWT"),
        ("oauth", "OAuth"),
        ("ios", "iOS"),
    ],
)
def test_canonicalize_skill_aliases(raw_skill: str, expected: str) -> None:
    """Known skill and soft-skill aliases should map to canonical display names."""
    from loker_pulse.processing.canonicalizer import canonicalize_skill

    assert canonicalize_skill(raw_skill) == expected


def test_canonicalize_skill_list_deduplicates_preserving_order() -> None:
    """Alias duplicates and casing variants should collapse while preserving order."""
    from loker_pulse.processing.canonicalizer import canonicalize_skill_list

    raw = ["ReactJS", "  ", "TypeScript", "react.js", "ts", "FastAPI", "fastapi", "React"]
    assert canonicalize_skill_list(raw) == ["React", "TypeScript", "FastAPI"]


def test_canonicalize_extraction_fields_normalizes_all_list_columns() -> None:
    """All list attributes of an extracted job payload should be canonicalized."""
    from loker_pulse.processing.canonicalizer import canonicalize_extraction_fields

    payload = {
        "role_category": "Backend",
        "programming_languages": ["golang", "Go", "py"],
        "frameworks_libraries": ["springboot", "Spring Boot", "expressjs"],
        "databases": ["postgres", "psql", "mongo"],
        "cloud_devops_tools": ["k8s", "amazon web services", "cicd"],
        "architecture_concepts": ["microservices", "Microservices", "REST API"],
        "ai_dev_tools": ["copilot", "GitHub Copilot", "cursor"],
        "soft_skills": ["good communication", "team player", "problem-solving"],
        "ats_keywords": ["golang", "k8s", "postgres", "Go", "Kubernetes"],
    }

    normalized = canonicalize_extraction_fields(payload)
    assert normalized["programming_languages"] == ["Go", "Python"]
    assert normalized["frameworks_libraries"] == ["Spring Boot", "Express.js"]
    assert normalized["databases"] == ["PostgreSQL", "MongoDB"]
    assert normalized["cloud_devops_tools"] == ["Kubernetes", "AWS", "CI/CD"]
    assert normalized["architecture_concepts"] == ["Microservices", "REST API"]
    assert normalized["ai_dev_tools"] == ["GitHub Copilot", "Cursor"]
    assert normalized["soft_skills"] == ["Communication", "Teamwork", "Problem Solving"]
    assert normalized["ats_keywords"] == ["Go", "Kubernetes", "PostgreSQL"]


def test_canonicalize_splits_compound_tokens_and_avoids_mangling_short_names() -> None:
    """Compound tokens like C/C++ should split and lowercase brands/acronyms stay intact."""
    from loker_pulse.processing.canonicalizer import canonicalize_skill_list

    result = canonicalize_skill_list(["C/C++", "HTML/CSS", "JavaScript/TypeScript", "k6", "dbt"])
    assert result == [
        "C",
        "C++",
        "HTML",
        "CSS",
        "JavaScript",
        "TypeScript",
        "k6",
        "dbt",
    ]


def test_canonicalize_extraction_fields_enforces_cross_column_ownership() -> None:
    """Node.js/.NET move to frameworks, Jira/Confluence leave cloud, SQL leaves databases."""
    from loker_pulse.processing.canonicalizer import canonicalize_extraction_fields

    payload = {
        "programming_languages": ["TypeScript", "Node.js", ".NET"],
        "frameworks_libraries": ["React", "node"],
        "databases": ["PostgreSQL", "SQL"],
        "cloud_devops_tools": ["AWS", "Jira", "Confluence", "ELK"],
        "architecture_concepts": [],
        "ai_dev_tools": [],
        "soft_skills": [],
        "ats_keywords": ["Node.js", ".NET", "Jira"],
    }

    normalized = canonicalize_extraction_fields(payload)
    assert normalized["programming_languages"] == ["TypeScript"]
    assert normalized["frameworks_libraries"] == ["React", "Node.js", ".NET"]
    assert normalized["databases"] == ["PostgreSQL"]
    assert normalized["cloud_devops_tools"] == ["AWS", "Elasticsearch"]
    assert normalized["ats_keywords"] == ["Node.js", ".NET", "Jira"]
