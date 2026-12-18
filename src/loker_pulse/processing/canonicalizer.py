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
    "java": "Java",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "dart": "Dart",
    "php": "PHP",
    "ruby": "Ruby",
    "rust": "Rust",
    "scala": "Scala",
    "sql": "SQL",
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
    # Databases
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mariadb": "MariaDB",
    "mongo": "MongoDB",
    "mongodb": "MongoDB",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "redis": "Redis",
    "elastic": "Elasticsearch",
    "elasticsearch": "Elasticsearch",
    "elastic search": "Elasticsearch",
    "sqlite": "SQLite",
    "dynamodb": "DynamoDB",
    "aws dynamodb": "DynamoDB",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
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
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ci cd": "CI/CD",
    "github actions": "GitHub Actions",
    "gitlab ci": "GitLab CI",
    "gitlab ci/cd": "GitLab CI",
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


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize a single skill or soft-skill string to its canonical display name."""
    cleaned = _WS_RE.sub(" ", raw_skill).strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in SKILL_ALIASES:
        return SKILL_ALIASES[lowered]
    if cleaned.islower():
        return cleaned.title()
    return cleaned


def canonicalize_skill_list(skills: Sequence[str]) -> list[str]:
    """Canonicalize and deduplicate a list of skills while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in skills:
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
    """Return a shallow copy of extracted job fields with all skill lists canonicalized."""
    updated = dict(data)
    for field in EXTRACTION_LIST_FIELDS:
        values = updated.get(field) or []
        updated[field] = canonicalize_skill_list(values)
    return updated
