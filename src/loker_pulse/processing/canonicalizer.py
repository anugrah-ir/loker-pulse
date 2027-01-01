"""Deterministic skill and soft-skill canonicalization for extracted job data."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_WS_RE = re.compile(r"\s+")

SKILL_ALIASES: dict[str, str] = {
    # Programming Languages
    "go": "Go",
    "golang": "Go",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "c#": "C#",
    "csharp": "C#",
    "c sharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "c": "C",
    "java": "Java",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "ios": "iOS",
    "dart": "Dart",
    "php": "PHP",
    "ruby": "Ruby",
    "rust": "Rust",
    "scala": "Scala",
    "sql": "SQL",
    "pl/sql": "PL/SQL",
    "t-sql": "T-SQL",
    "bash": "Bash",
    "shell": "Bash",
    "html": "HTML",
    "html5": "HTML",
    "css": "CSS",
    "css3": "CSS",
    # Frameworks & Libraries
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "react js": "React",
    "next": "Next.js",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "next js": "Next.js",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "vue js": "Vue.js",
    "nuxt": "Nuxt.js",
    "nuxtjs": "Nuxt.js",
    "nuxt.js": "Nuxt.js",
    "angular": "Angular",
    "angularjs": "Angular",
    "svelte": "Svelte",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node js": "Node.js",
    "express": "Express.js",
    "expressjs": "Express.js",
    "express.js": "Express.js",
    "nest": "NestJS",
    "nestjs": "NestJS",
    "nest.js": "NestJS",
    "spring": "Spring Boot",
    "springboot": "Spring Boot",
    "spring boot": "Spring Boot",
    ".net": ".NET",
    "dotnet": ".NET",
    ".net core": ".NET",
    "asp.net": ".NET",
    "asp.net core": ".NET",
    "tailwind": "Tailwind CSS",
    "tailwindcss": "Tailwind CSS",
    "tailwind css": "Tailwind CSS",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "laravel": "Laravel",
    "codeigniter": "CodeIgniter",
    "gin": "Gin",
    "fiber": "Fiber",
    "echo": "Echo",
    "flutter": "Flutter",
    "react native": "React Native",
    "react-native": "React Native",
    "jetpack compose": "Jetpack Compose",
    "swiftui": "SwiftUI",
    "ruby on rails": "Ruby on Rails",
    "rails": "Ruby on Rails",
    "pandas": "Pandas",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "langchain": "LangChain",
    "deck.gl": "deck.gl",
    "rxjs": "RxJS",
    "unity": "Unity",
    # Databases
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mariadb": "MariaDB",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "mssql": "SQL Server",
    "ms-sql server": "SQL Server",
    "ms sql server": "SQL Server",
    "ms sql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "redis": "Redis",
    "elastic": "Elasticsearch",
    "elasticsearch": "Elasticsearch",
    "elastic search": "Elasticsearch",
    "elk": "Elasticsearch",
    "elk stack": "Elasticsearch",
    "sqlite": "SQLite",
    "dynamodb": "DynamoDB",
    "aws dynamodb": "DynamoDB",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "redshift": "Redshift",
    "amazon redshift": "Redshift",
    "aws redshift": "Redshift",
    "dataverse": "Dataverse",
    "microsoft dataverse": "Dataverse",
    "clickhouse": "ClickHouse",
    "duckdb": "DuckDB",
    "cassandra": "Cassandra",
    "firestore": "Firestore",
    "firebase": "Firebase",
    "supabase": "Supabase",
    "oracle": "Oracle DB",
    "oracle db": "Oracle DB",
    # Cloud & DevOps
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "s3": "AWS S3",
    "aws s3": "AWS S3",
    "rds": "AWS RDS",
    "aws rds": "AWS RDS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ci cd": "CI/CD",
    "github": "GitHub",
    "github actions": "GitHub Actions",
    "gitlab": "GitLab",
    "gitlab ci": "GitLab CI",
    "gitlab ci/cd": "GitLab CI",
    "dbt": "dbt",
    "k6": "k6",
    "npm": "npm",
    "pnpm": "pnpm",
    "jwt": "JWT",
    "oauth": "OAuth",
    "nosql": "NoSQL",
    "rdbms": "RDBMS",
    "jenkins": "Jenkins",
    "terraform": "Terraform",
    "ansible": "Ansible",
    "helm": "Helm",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "rabbitmq": "RabbitMQ",
    "prometheus": "Prometheus",
    "grafana": "Grafana",
    "datadog": "Datadog",
    "nginx": "Nginx",
    "linux": "Linux",
    "git": "Git",
    "argo cd": "Argo CD",
    "argocd": "Argo CD",
    # Architecture & Concepts
    "microservices": "Microservices",
    "microservice": "Microservices",
    "rest": "REST API",
    "rest api": "REST API",
    "restful api": "REST API",
    "restful": "REST API",
    "graphql": "GraphQL",
    "grpc": "gRPC",
    "clean architecture": "Clean Architecture",
    "event-driven": "Event-Driven Architecture",
    "event driven": "Event-Driven Architecture",
    "event-driven architecture": "Event-Driven Architecture",
    "ddd": "Domain-Driven Design",
    "domain-driven design": "Domain-Driven Design",
    "tdd": "Test-Driven Development",
    "test-driven development": "Test-Driven Development",
    "solid": "SOLID Principles",
    "system design": "System Design",
    "distributed systems": "Distributed Systems",
    # AI Dev Tools
    "copilot": "GitHub Copilot",
    "github copilot": "GitHub Copilot",
    "cursor": "Cursor",
    "claude": "Claude",
    "claude code": "Claude Code",
    "chatgpt": "ChatGPT",
    "gemini": "Gemini",
    "openai": "OpenAI",
    "llm": "LLMs",
    "llms": "LLMs",
    # Soft Skills
    "communication": "Communication",
    "good communication": "Communication",
    "communication skills": "Communication",
    "komunikasi yang baik": "Communication",
    "problem solving": "Problem Solving",
    "problem-solving": "Problem Solving",
    "teamwork": "Teamwork",
    "team player": "Teamwork",
    "collaboration": "Teamwork",
    "mampu bekerja dalam tim": "Teamwork",
    "leadership": "Leadership",
    "adaptability": "Adaptability",
    "critical thinking": "Critical Thinking",
    "analytical thinking": "Analytical Thinking",
    "time management": "Time Management",
    "attention to detail": "Attention to Detail",
    "mentoring": "Mentoring",
    "agile": "Agile",
    "scrum": "Scrum",
}

EXTRACTION_LIST_FIELDS: tuple[str, ...] = (
    "programming_languages",
    "frameworks_libraries",
    "databases",
    "cloud_devops_tools",
    "architecture_concepts",
    "ai_dev_tools",
    "soft_skills",
    "ats_keywords",
)

_COMPOUND_SPLITS: dict[str, tuple[str, ...]] = {
    "c/c++": ("C", "C++"),
    "html/css": ("HTML", "CSS"),
    "javascript/typescript": ("JavaScript", "TypeScript"),
    "js/ts": ("JavaScript", "TypeScript"),
    "java/kotlin": ("Java", "Kotlin"),
}

_LANGUAGE_TO_FRAMEWORK: frozenset[str] = frozenset({"node.js", ".net"})
_NON_DATABASE_TOKENS: frozenset[str] = frozenset({"sql"})
_NON_CLOUD_TOOLS: frozenset[str] = frozenset({"jira", "confluence"})


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize a single skill or soft-skill string to its canonical display name."""
    cleaned = _WS_RE.sub(" ", raw_skill).strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    # Preserve lowercase identifiers containing digits or punctuation (e.g., k6, deck.gl)
    if cleaned.islower() and cleaned.replace(" ", "").isalpha() and len(cleaned) >= 4:
        return cleaned.title()
    return cleaned


def _expand_skill_tokens(raw_skill: str) -> list[str]:
    cleaned = _WS_RE.sub(" ", raw_skill).strip()
    if not cleaned:
        return []
    split_items = _COMPOUND_SPLITS.get(cleaned.lower())
    if split_items is not None:
        return list(split_items)
    return [cleaned]


def canonicalize_skill_list(skills: Sequence[str]) -> list[str]:
    """Canonicalize and deduplicate a list of skills while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw_item in skills:
        for item in _expand_skill_tokens(raw_item):
            canonical = canonicalize_skill(item)
            if not canonical:
                continue
            dedupe_key = canonical.lower()
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            result.append(canonical)
    return result


def canonicalize_extraction_fields(data: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize all skill lists and enforce cross-column category ownership."""
    updated = dict(data)
    for field in EXTRACTION_LIST_FIELDS:
        values = updated.get(field) or []
        updated[field] = canonicalize_skill_list(values)

    langs: list[str] = []
    moved_frameworks: list[str] = []
    for skill in updated["programming_languages"]:
        if skill.lower() in _LANGUAGE_TO_FRAMEWORK:
            moved_frameworks.append(skill)
        else:
            langs.append(skill)
    updated["programming_languages"] = langs
    if moved_frameworks:
        updated["frameworks_libraries"] = canonicalize_skill_list(
            [*updated["frameworks_libraries"], *moved_frameworks]
        )

    updated["databases"] = [
        skill for skill in updated["databases"] if skill.lower() not in _NON_DATABASE_TOKENS
    ]
    updated["cloud_devops_tools"] = [
        skill for skill in updated["cloud_devops_tools"] if skill.lower() not in _NON_CLOUD_TOOLS
    ]
    return updated
