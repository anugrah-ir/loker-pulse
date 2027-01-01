"""Resume skill extraction and market gap analysis against DuckDB job listings."""

from __future__ import annotations

import io
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from statistics import median
from typing import Any

import duckdb
import pandas as pd

from loker_pulse.analytics.queries import MarketFilters, _build_where_clause
from loker_pulse.processing.canonicalizer import (
    SKILL_ALIASES,
    canonicalize_skill,
    canonicalize_skill_list,
)

TECH_SKILL_COLUMNS: tuple[str, ...] = (
    "programming_languages",
    "frameworks_libraries",
    "databases",
    "cloud_devops_tools",
    "architecture_concepts",
    "ai_dev_tools",
)

# Short terms that collide with common English words unless capitalized properly.
_CASE_SENSITIVE_SHORT: frozenset[str] = frozenset({"go", "c", "r", "ts", "js", "py"})


def _build_token_pattern(token: str) -> re.Pattern[str]:
    flags = 0 if token.lower() in _CASE_SENSITIVE_SHORT else re.IGNORECASE
    escaped = re.escape(token)
    leading = r"(?<![A-Za-z0-9_+#.])" if not token.startswith(".") else r"(?<![A-Za-z0-9_+#])"
    return re.compile(rf"{leading}{escaped}(?![A-Za-z0-9_+#]|\.[A-Za-z0-9])", flags)


def _normalize_list_value(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v]
    if hasattr(value, "tolist"):
        raw = value.tolist()
        if isinstance(raw, list):
            return [str(v) for v in raw if v]
    return []


def extract_text_from_upload(filename: str, data: bytes) -> str:
    """Extract UTF-8 text from uploaded Markdown/text files or PDF (when pypdf is installed)."""
    lower = filename.strip().lower()
    if lower.endswith((".md", ".markdown", ".txt")):
        return data.decode("utf-8", errors="replace")
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ValueError(
                "PDF parsing requires the optional 'pypdf' package. "
                "Install it with `pip install pypdf`, or upload a .md/.txt file or paste text."
            ) from exc
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(
        f"Unsupported resume file type for '{filename}'. Upload .md, .txt, or .pdf."
    )


def extract_skills_from_text(
    text: str,
    known_skills: Sequence[str] | None = None,
) -> list[str]:
    """Detect canonicalized technical skills in resume text while avoiding prose collisions."""
    if not text or not text.strip():
        return []

    found: list[str] = []
    seen: set[str] = set()
    allowed_lower = {s.strip().lower() for s in known_skills} if known_skills is not None else None

    def _record(canonical: str) -> None:
        if not canonical:
            return
        key = canonical.lower()
        if allowed_lower is not None and key not in allowed_lower:
            return
        if key not in seen:
            seen.add(key)
            found.append(canonical)

    candidates: list[tuple[str, str]] = []
    for alias, canonical in SKILL_ALIASES.items():
        if alias == "go":
            candidates.append(("Go", canonical))
        elif alias == "c":
            candidates.append(("C", canonical))
        elif alias in _CASE_SENSITIVE_SHORT:
            candidates.append((alias.upper(), canonical))
        else:
            candidates.append((alias, canonical))

    if known_skills is not None:
        for skill in known_skills:
            if skill.lower() in _CASE_SENSITIVE_SHORT:
                candidates.append((skill, skill))
            else:
                candidates.append((skill, canonicalize_skill(skill)))

    # Prefer order of caller's known_skills if provided; otherwise order of match discovery.
    matched_keys: set[str] = set()
    for token, canonical in candidates:
        canon_key = canonical.lower()
        if canon_key in matched_keys:
            continue
        if allowed_lower is not None and canon_key not in allowed_lower:
            continue
        if _build_token_pattern(token).search(text):
            matched_keys.add(canon_key)

    if known_skills is not None:
        for skill in known_skills:
            if skill.lower() in matched_keys:
                _record(skill)
    else:
        for _token, canonical in candidates:
            if canonical.lower() in matched_keys:
                _record(canonical)
    return found


def get_known_market_skills(conn: duckdb.DuckDBPyConnection) -> list[str]:
    """Return all distinct canonical technical and ATS skills stored in extracted_jobs."""
    all_cols = (*TECH_SKILL_COLUMNS, "ats_keywords")
    concat_expr = " || ".join(f"COALESCE({col}, [])" for col in all_cols)
    rows = conn.execute(
        f"""
        SELECT DISTINCT skill
        FROM (SELECT UNNEST({concat_expr}) AS skill FROM extracted_jobs)
        WHERE skill IS NOT NULL AND TRIM(skill) != ''
        ORDER BY 1
        """
    ).fetchall()
    return [row[0] for row in rows]


def analyze_resume_gap(
    conn: duckdb.DuckDBPyConnection,
    user_skills: Sequence[str],
    *,
    filters: MarketFilters | None = None,
    top_missing: int = 15,
    top_jobs: int = 20,
) -> dict[str, Any]:
    """Compare user skills against filtered extracted jobs and estimate missing-skill lift."""
    normalized_user = canonicalize_skill_list(user_skills)
    user_set = {s.lower() for s in normalized_user}

    where_sql, params = _build_where_clause(filters)
    sql = f"""
        SELECT
            c.job_uid,
            c.title,
            c.company_normalized AS company,
            c.city_normalized AS city,
            COALESCE(e.role_category, 'Unspecified') AS role_category,
            COALESCE(e.seniority, 'Unspecified') AS seniority,
            COALESCE(e.work_mode, 'Unspecified') AS work_mode,
            c.salary_min_idr_mo,
            c.salary_max_idr_mo,
            c.url,
            e.programming_languages,
            e.frameworks_libraries,
            e.databases,
            e.cloud_devops_tools,
            e.architecture_concepts,
            e.ai_dev_tools,
            e.ats_keywords
        FROM clean_jobs c
        INNER JOIN extracted_jobs e ON c.job_uid = e.job_uid
        WHERE {where_sql}
    """
    df = conn.execute(sql, params).df()
    empty_df = pd.DataFrame()
    if df.empty:
        return {
            "user_skills": normalized_user,
            "matched_job_count": 0,
            "avg_skill_coverage_pct": 0.0,
            "best_match_pct": 0.0,
            "baseline_median_salary_idr": None,
            "missing_skills": empty_df,
            "missing_ats_keywords": empty_df,
            "matched_jobs": empty_df,
        }

    all_midpoints: list[float] = []
    missing_counts: Counter[str] = Counter()
    missing_ats_counts: Counter[str] = Counter()
    skill_salaries: dict[str, list[float]] = defaultdict(list)
    canonical_display: dict[str, str] = {}
    job_rows: list[dict[str, Any]] = []
    coverages: list[float] = []

    for row in df.to_dict(orient="records"):
        job_skill_map: dict[str, str] = {}
        for col in TECH_SKILL_COLUMNS:
            for item in _normalize_list_value(row.get(col)):
                canon = canonicalize_skill(item)
                if canon:
                    key = canon.lower()
                    job_skill_map.setdefault(key, canon)
                    canonical_display.setdefault(key, canon)

        ats_map: dict[str, str] = {}
        for item in _normalize_list_value(row.get("ats_keywords")):
            canon = canonicalize_skill(item)
            if canon:
                key = canon.lower()
                ats_map.setdefault(key, canon)
                canonical_display.setdefault(key, canon)

        sal_min = row.get("salary_min_idr_mo")
        sal_max = row.get("salary_max_idr_mo")
        midpoint: float | None = None
        if pd.notna(sal_min) or pd.notna(sal_max):
            lo = float(sal_min) if pd.notna(sal_min) else float(sal_max)
            hi = float(sal_max) if pd.notna(sal_max) else float(sal_min)
            midpoint = (lo + hi) / 2.0
            all_midpoints.append(midpoint)

        matched = [job_skill_map[k] for k in job_skill_map if k in user_set]
        missing = [job_skill_map[k] for k in job_skill_map if k not in user_set]
        for k in job_skill_map:
            if k not in user_set:
                missing_counts[k] += 1
                if midpoint is not None:
                    skill_salaries[k].append(midpoint)
        for k in ats_map:
            if k not in user_set:
                missing_ats_counts[k] += 1

        if job_skill_map:
            pct = round(100.0 * len(matched) / len(job_skill_map), 1)
            coverages.append(pct)
        else:
            pct = 0.0

        job_rows.append(
            {
                "title": row["title"],
                "company": row["company"],
                "city": row["city"],
                "role_category": row["role_category"],
                "seniority": row["seniority"],
                "work_mode": row["work_mode"],
                "match_score_pct": pct,
                "matched_skills": ", ".join(matched),
                "missing_skills": ", ".join(missing),
                "salary_min_idr_mo": sal_min,
                "salary_max_idr_mo": sal_max,
                "url": row["url"],
            }
        )

    total_jobs = len(df)
    baseline_median = int(round(median(all_midpoints))) if all_midpoints else None

    missing_records: list[dict[str, Any]] = []
    for key, count in missing_counts.most_common(top_missing):
        sal_samples = skill_salaries.get(key, [])
        med_with = int(round(median(sal_samples))) if len(sal_samples) >= 2 else None
        lift = (
            med_with - baseline_median
            if med_with is not None and baseline_median is not None
            else None
        )
        missing_records.append(
            {
                "skill": canonical_display[key],
                "job_count": count,
                "demand_pct": round(100.0 * count / total_jobs, 1),
                "salary_samples": len(sal_samples),
                "median_salary_with_idr": med_with,
                "salary_lift_idr": lift,
            }
        )

    missing_ats_records = [
        {
            "skill": canonical_display[key],
            "job_count": count,
            "demand_pct": round(100.0 * count / total_jobs, 1),
        }
        for key, count in missing_ats_counts.most_common(top_missing)
    ]

    matched_df = pd.DataFrame(job_rows).sort_values(
        by=["match_score_pct", "title"],
        ascending=[False, True],
    )

    return {
        "user_skills": normalized_user,
        "matched_job_count": total_jobs,
        "avg_skill_coverage_pct": round(sum(coverages) / len(coverages), 1) if coverages else 0.0,
        "best_match_pct": (
            float(matched_df["match_score_pct"].max()) if not matched_df.empty else 0.0
        ),
        "baseline_median_salary_idr": baseline_median,
        "missing_skills": pd.DataFrame(missing_records),
        "missing_ats_keywords": pd.DataFrame(missing_ats_records),
        "matched_jobs": matched_df.head(top_jobs).reset_index(drop=True),
    }
