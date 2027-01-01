"""DuckDB SQL analytics queries for LokerPulse market intelligence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import duckdb
import pandas as pd

ALLOWED_SKILL_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "programming_languages",
        "frameworks_libraries",
        "databases",
        "cloud_devops_tools",
        "architecture_concepts",
        "ai_dev_tools",
        "soft_skills",
        "ats_keywords",
    }
)

ALLOWED_CATEGORY_COLUMNS: Final[dict[str, str]] = {
    "role_category": "COALESCE(e.role_category, 'Unspecified')",
    "seniority": "COALESCE(e.seniority, 'Unspecified')",
    "work_mode": "COALESCE(e.work_mode, 'Unspecified')",
    "english_proficiency": "COALESCE(e.english_proficiency, 'Not Mentioned')",
    "city_normalized": "COALESCE(c.city_normalized, 'Remote/Other')",
    "source": "COALESCE(c.source, 'unknown')",
}

ALLOWED_SALARY_GROUPS: Final[dict[str, str]] = {
    "role_category": "COALESCE(e.role_category, 'Unspecified')",
    "seniority": "COALESCE(e.seniority, 'Unspecified')",
    "work_mode": "COALESCE(e.work_mode, 'Unspecified')",
}

DEFAULT_COOCCURRENCE_COLUMNS: Final[tuple[str, ...]] = (
    "programming_languages",
    "frameworks_libraries",
    "databases",
    "cloud_devops_tools",
)

_SALARY_MIDPOINT_EXPR = (
    "(COALESCE(c.salary_min_idr_mo, c.salary_max_idr_mo) "
    "+ COALESCE(c.salary_max_idr_mo, c.salary_min_idr_mo)) / 2.0"
)


@dataclass(frozen=True)
class MarketFilters:
    """Sidebar filter selections applied uniformly across dashboard queries."""

    role_categories: Sequence[str] | None = None
    seniorities: Sequence[str] | None = None
    work_modes: Sequence[str] | None = None
    cities: Sequence[str] | None = None
    sources: Sequence[str] | None = None
    exclude_other_roles: bool = False
    salary_only: bool = False
    posted_after: date | None = None
    posted_before: date | None = None


def _build_where_clause(filters: MarketFilters | None) -> tuple[str, list[Any]]:
    clauses: list[str] = ["COALESCE(c.is_duplicate, FALSE) = FALSE"]
    params: list[Any] = []

    if filters is not None:
        if filters.exclude_other_roles:
            clauses.append("COALESCE(c.is_swe_relevant, TRUE) = TRUE")
            clauses.append("COALESCE(e.role_category, '') != 'Other'")
        if filters.salary_only:
            clauses.append(
                "(c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL)"
            )
        if filters.posted_after is not None:
            clauses.append("c.posted_at >= ?")
            params.append(filters.posted_after)
        if filters.posted_before is not None:
            clauses.append("c.posted_at <= ?")
            params.append(filters.posted_before)
        filter_specs: tuple[tuple[str, Sequence[str] | None], ...] = (
            ("e.role_category", filters.role_categories),
            ("e.seniority", filters.seniorities),
            ("e.work_mode", filters.work_modes),
            ("c.city_normalized", filters.cities),
            ("c.source", filters.sources),
        )
        for col_expr, values in filter_specs:
            if values:
                clean_vals = list(values)
                placeholders = ", ".join(["?"] * len(clean_vals))
                clauses.append(f"{col_expr} IN ({placeholders})")
                params.extend(clean_vals)

    return " AND ".join(clauses), params


def get_filter_options(
    conn: duckdb.DuckDBPyConnection,
    *,
    exclude_other_roles: bool = False,
) -> dict[str, list[str]]:
    """Fetch distinct available filter values from clean and extracted tables."""
    role_exclude_sql = (
        " AND COALESCE(c.is_swe_relevant, TRUE) = TRUE AND e.role_category != 'Other'"
        if exclude_other_roles
        else ""
    )
    clean_exclude_sql = (
        " AND COALESCE(c.is_swe_relevant, TRUE) = TRUE" if exclude_other_roles else ""
    )
    queries = {
        "role_category": (
            "SELECT DISTINCT e.role_category FROM extracted_jobs e "
            "JOIN clean_jobs c ON c.job_uid = e.job_uid "
            "WHERE COALESCE(c.is_duplicate, FALSE) = FALSE AND e.role_category IS NOT NULL"
            f"{role_exclude_sql} "
            "ORDER BY 1"
        ),
        "seniority": (
            "SELECT DISTINCT e.seniority FROM extracted_jobs e "
            "JOIN clean_jobs c ON c.job_uid = e.job_uid "
            "WHERE COALESCE(c.is_duplicate, FALSE) = FALSE AND e.seniority IS NOT NULL"
            f"{role_exclude_sql} "
            "ORDER BY 1"
        ),
        "work_mode": (
            "SELECT DISTINCT e.work_mode FROM extracted_jobs e "
            "JOIN clean_jobs c ON c.job_uid = e.job_uid "
            "WHERE COALESCE(c.is_duplicate, FALSE) = FALSE AND e.work_mode IS NOT NULL"
            f"{role_exclude_sql} "
            "ORDER BY 1"
        ),
        "city_normalized": (
            "SELECT DISTINCT c.city_normalized FROM clean_jobs c "
            "WHERE COALESCE(c.is_duplicate, FALSE) = FALSE AND c.city_normalized IS NOT NULL"
            f"{clean_exclude_sql} "
            "ORDER BY 1"
        ),
        "source": (
            "SELECT DISTINCT c.source FROM clean_jobs c "
            "WHERE COALESCE(c.is_duplicate, FALSE) = FALSE AND c.source IS NOT NULL"
            f"{clean_exclude_sql} "
            "ORDER BY 1"
        ),
    }
    return {
        key: [row[0] for row in conn.execute(sql).fetchall()]
        for key, sql in queries.items()
    }


def get_date_bounds(conn: duckdb.DuckDBPyConnection) -> tuple[date | None, date | None]:
    """Return earliest and latest non-null posted_at dates among unique clean jobs."""
    row = conn.execute(
        """
        SELECT MIN(posted_at), MAX(posted_at)
        FROM clean_jobs
        WHERE COALESCE(is_duplicate, FALSE) = FALSE
          AND posted_at IS NOT NULL
        """
    ).fetchone()
    if not row:
        return (None, None)
    return (row[0], row[1])


def get_summary_kpis(
    conn: duckdb.DuckDBPyConnection,
    filters: MarketFilters | None = None,
) -> dict[str, Any]:
    """Compute top-level summary metrics for filtered job listings."""
    where_sql, params = _build_where_clause(filters)
    sql = f"""
        SELECT
            COUNT(*) AS total_jobs,
            COUNT(e.job_uid) AS extracted_jobs,
            COUNT(CASE
                WHEN c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL
                THEN 1
            END) AS jobs_with_salary,
            MEDIAN(
                CASE
                    WHEN c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL
                    THEN {_SALARY_MIDPOINT_EXPR}
                END
            ) AS median_salary_idr,
            COUNT(CASE
                WHEN e.work_mode IN ('Onsite', 'Hybrid', 'Remote')
                THEN 1
            END) AS work_mode_known_jobs,
            100.0 * COUNT(CASE WHEN e.work_mode IN ('Remote', 'Hybrid') THEN 1 END)
                / NULLIF(COUNT(CASE
                    WHEN e.work_mode IN ('Onsite', 'Hybrid', 'Remote')
                    THEN 1
                END), 0) AS remote_hybrid_pct
        FROM clean_jobs c
        LEFT JOIN extracted_jobs e ON c.job_uid = e.job_uid
        WHERE {where_sql}
    """
    row = conn.execute(sql, params).fetchone()
    total_jobs = int(row[0] or 0)
    extracted_jobs = int(row[1] or 0)
    jobs_with_salary = int(row[2] or 0)
    median_salary = int(round(row[3])) if row[3] is not None else None
    work_mode_known_jobs = int(row[4] or 0)
    remote_hybrid_pct = float(row[5]) if row[5] is not None else None
    return {
        "total_jobs": total_jobs,
        "extracted_jobs": extracted_jobs,
        "work_mode_known_jobs": work_mode_known_jobs,
        "jobs_with_salary": jobs_with_salary,
        "median_salary_idr": median_salary,
        "remote_hybrid_pct": remote_hybrid_pct,
    }


def get_categorical_distribution(
    conn: duckdb.DuckDBPyConnection,
    column: str,
    filters: MarketFilters | None = None,
) -> pd.DataFrame:
    """Return job counts grouped by a validated categorical column."""
    if column not in ALLOWED_CATEGORY_COLUMNS:
        raise ValueError(f"Unsupported category column: {column}")

    col_expr = ALLOWED_CATEGORY_COLUMNS[column]
    where_sql, params = _build_where_clause(filters)
    sql = f"""
        SELECT
            {col_expr} AS category,
            COUNT(*) AS job_count
        FROM clean_jobs c
        LEFT JOIN extracted_jobs e ON c.job_uid = e.job_uid
        WHERE {where_sql}
        GROUP BY 1
        ORDER BY job_count DESC, category ASC
    """
    return conn.execute(sql, params).df()


def get_top_skills(
    conn: duckdb.DuckDBPyConnection,
    skill_column: str,
    limit: int = 15,
    filters: MarketFilters | None = None,
) -> pd.DataFrame:
    """Return top skills in a validated VARCHAR[] column using DuckDB UNNEST."""
    if skill_column not in ALLOWED_SKILL_COLUMNS:
        raise ValueError(f"Unsupported skill column: {skill_column}")

    where_sql, params = _build_where_clause(filters)
    sql = f"""
        WITH filtered AS (
            SELECT c.job_uid, e.{skill_column} AS skills
            FROM clean_jobs c
            INNER JOIN extracted_jobs e ON c.job_uid = e.job_uid
            WHERE {where_sql}
        ),
        total AS (
            SELECT NULLIF(COUNT(*), 0) AS total_count FROM filtered
        ),
        exploded AS (
            SELECT DISTINCT job_uid, UNNEST(skills) AS skill
            FROM filtered
            WHERE skills IS NOT NULL
        )
        SELECT
            exploded.skill AS skill,
            COUNT(*) AS job_count,
            ROUND(100.0 * COUNT(*) / MAX(total.total_count), 1) AS share_pct
        FROM exploded
        CROSS JOIN total
        WHERE exploded.skill IS NOT NULL AND TRIM(exploded.skill) != ''
        GROUP BY exploded.skill
        ORDER BY job_count DESC, exploded.skill ASC
        LIMIT ?
    """
    return conn.execute(sql, [*params, limit]).df()


def get_skill_cooccurrence(
    conn: duckdb.DuckDBPyConnection,
    top_n: int = 15,
    categories: Sequence[str] | None = None,
    filters: MarketFilters | None = None,
) -> pd.DataFrame:
    """Compute a symmetric top-N x top-N co-occurrence matrix across tech stacks."""
    cols = list(categories) if categories is not None else list(DEFAULT_COOCCURRENCE_COLUMNS)
    for col in cols:
        if col not in ALLOWED_SKILL_COLUMNS:
            raise ValueError(f"Unsupported skill column: {col}")
    if not cols:
        return pd.DataFrame()

    concat_expr = " || ".join(f"COALESCE(e.{col}, [])" for col in cols)
    where_sql, params = _build_where_clause(filters)

    sql = f"""
        WITH filtered AS (
            SELECT c.job_uid, ({concat_expr}) AS all_skills
            FROM clean_jobs c
            INNER JOIN extracted_jobs e ON c.job_uid = e.job_uid
            WHERE {where_sql}
        ),
        job_skills AS (
            SELECT DISTINCT job_uid, UNNEST(all_skills) AS skill
            FROM filtered
            WHERE all_skills IS NOT NULL
        ),
        top_skills AS (
            SELECT skill, COUNT(*) AS freq
            FROM job_skills
            WHERE skill IS NOT NULL AND TRIM(skill) != ''
            GROUP BY skill
            ORDER BY freq DESC, skill ASC
            LIMIT ?
        ),
        filtered_pairs AS (
            SELECT
                a.skill AS skill_a,
                b.skill AS skill_b,
                COUNT(*) AS co_count
            FROM job_skills a
            INNER JOIN job_skills b ON a.job_uid = b.job_uid
            INNER JOIN top_skills ta ON a.skill = ta.skill
            INNER JOIN top_skills tb ON b.skill = tb.skill
            GROUP BY a.skill, b.skill
        )
        SELECT skill_a, skill_b, co_count
        FROM filtered_pairs
    """
    pair_df = conn.execute(sql, [*params, top_n]).df()
    if pair_df.empty:
        return pd.DataFrame()

    # Preserve frequency order from the diagonal (skill_a == skill_b), avoiding a second scan.
    diag_df = pair_df[pair_df["skill_a"] == pair_df["skill_b"]].sort_values(
        by=["co_count", "skill_a"],
        ascending=[False, True],
    )
    ordered_skills = diag_df["skill_a"].tolist()
    matrix = (
        pair_df.pivot(index="skill_a", columns="skill_b", values="co_count")
        .reindex(index=ordered_skills, columns=ordered_skills, fill_value=0)
        .fillna(0)
        .astype(int)
    )
    return matrix


def get_salary_benchmarks(
    conn: duckdb.DuckDBPyConnection,
    group_by: str = "role_category",
    filters: MarketFilters | None = None,
) -> pd.DataFrame:
    """Compute sample count, P25, Median, and P75 monthly IDR salary by group."""
    if group_by not in ALLOWED_SALARY_GROUPS:
        raise ValueError(f"Unsupported salary benchmark grouping: {group_by}")

    group_expr = ALLOWED_SALARY_GROUPS[group_by]
    where_sql, params = _build_where_clause(filters)
    sql = f"""
        WITH salary_rows AS (
            SELECT
                {group_expr} AS group_name,
                {_SALARY_MIDPOINT_EXPR} AS salary_midpoint_idr
            FROM clean_jobs c
            LEFT JOIN extracted_jobs e ON c.job_uid = e.job_uid
            WHERE {where_sql}
              AND (c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL)
        )
        SELECT
            group_name,
            COUNT(*) AS sample_count,
            ROUND(QUANTILE_CONT(salary_midpoint_idr, 0.25))::BIGINT AS p25_idr,
            ROUND(QUANTILE_CONT(salary_midpoint_idr, 0.50))::BIGINT AS median_idr,
            ROUND(QUANTILE_CONT(salary_midpoint_idr, 0.75))::BIGINT AS p75_idr
        FROM salary_rows
        GROUP BY group_name
        ORDER BY median_idr DESC, sample_count DESC
    """
    return conn.execute(sql, params).df()


def get_salary_samples(
    conn: duckdb.DuckDBPyConnection,
    filters: MarketFilters | None = None,
) -> pd.DataFrame:
    """Return individual job salary midpoints for box-plot distributions."""
    where_sql, params = _build_where_clause(filters)
    sql = f"""
        SELECT
            c.job_uid,
            c.title,
            c.company_normalized,
            c.city_normalized,
            COALESCE(e.role_category, 'Unspecified') AS role_category,
            COALESCE(e.seniority, 'Unspecified') AS seniority,
            COALESCE(e.work_mode, 'Unspecified') AS work_mode,
            c.salary_min_idr_mo,
            c.salary_max_idr_mo,
            {_SALARY_MIDPOINT_EXPR} AS salary_midpoint_idr
        FROM clean_jobs c
        LEFT JOIN extracted_jobs e ON c.job_uid = e.job_uid
        WHERE {where_sql}
          AND (c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL)
        ORDER BY salary_midpoint_idr DESC
    """
    return conn.execute(sql, params).df()


def search_job_listings(
    conn: duckdb.DuckDBPyConnection,
    search_text: str = "",
    filters: MarketFilters | None = None,
    limit: int = 200,
) -> pd.DataFrame:
    """Search filtered job postings across title, company, city, description, and ATS keywords."""
    where_sql, params = _build_where_clause(filters)
    query_params = list(params)
    search_clause = ""
    cleaned_search = search_text.strip()
    if cleaned_search:
        escaped = (
            cleaned_search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        pattern = f"%{escaped}%"
        search_clause = """
            AND (
                c.title ILIKE ? ESCAPE '\\'
                OR c.company_normalized ILIKE ? ESCAPE '\\'
                OR c.city_normalized ILIKE ? ESCAPE '\\'
                OR c.description_clean ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.programming_languages, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.frameworks_libraries, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.databases, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.cloud_devops_tools, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.architecture_concepts, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.ai_dev_tools, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.soft_skills, []), ' ') ILIKE ? ESCAPE '\\'
                OR array_to_string(COALESCE(e.ats_keywords, []), ' ') ILIKE ? ESCAPE '\\'
            )
        """
        query_params.extend([pattern] * 12)

    sql = f"""
        SELECT
            c.job_uid,
            c.title,
            c.company_normalized AS company,
            c.city_normalized AS city,
            c.source,
            COALESCE(e.role_category, 'Unspecified') AS role_category,
            COALESCE(e.seniority, 'Unspecified') AS seniority,
            e.min_years_exp,
            COALESCE(e.work_mode, 'Unspecified') AS work_mode,
            c.salary_min_idr_mo,
            c.salary_max_idr_mo,
            COALESCE(e.english_proficiency, 'Not Mentioned') AS english_proficiency,
            e.degree_required,
            c.posted_at,
            c.url,
            c.description_clean,
            e.programming_languages,
            e.frameworks_libraries,
            e.databases,
            e.cloud_devops_tools,
            e.architecture_concepts,
            e.ai_dev_tools,
            e.ats_keywords,
            e.soft_skills
        FROM clean_jobs c
        LEFT JOIN extracted_jobs e ON c.job_uid = e.job_uid
        WHERE {where_sql}
        {search_clause}
        ORDER BY c.posted_at DESC NULLS LAST, c.title ASC
        LIMIT ?
    """
    return conn.execute(sql, [*query_params, limit]).df()


_ALLOWED_TREND_BUCKETS: Final[frozenset[str]] = frozenset({"day", "week", "month"})


def get_market_trends(
    conn: duckdb.DuckDBPyConnection,
    *,
    filters: MarketFilters | None = None,
    bucket: str = "week",
) -> pd.DataFrame:
    """Aggregate posting volume, median salary, and remote/hybrid share by posted_at period."""
    if bucket not in _ALLOWED_TREND_BUCKETS:
        raise ValueError(f"Unsupported trend bucket: {bucket}")

    where_sql, params = _build_where_clause(filters)
    sql = f"""
        SELECT
            DATE_TRUNC('{bucket}', c.posted_at)::DATE AS period_start,
            COUNT(*) AS job_count,
            COUNT(CASE
                WHEN c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL
                THEN 1
            END) AS salary_sample_count,
            MEDIAN(
                CASE
                    WHEN c.salary_min_idr_mo IS NOT NULL OR c.salary_max_idr_mo IS NOT NULL
                    THEN {_SALARY_MIDPOINT_EXPR}
                END
            ) AS median_salary_idr,
            100.0 * COUNT(CASE WHEN e.work_mode IN ('Remote', 'Hybrid') THEN 1 END)
                / NULLIF(COUNT(CASE
                    WHEN e.work_mode IN ('Onsite', 'Hybrid', 'Remote')
                    THEN 1
                END), 0) AS remote_hybrid_pct
        FROM clean_jobs c
        LEFT JOIN extracted_jobs e ON c.job_uid = e.job_uid
        WHERE {where_sql}
          AND c.posted_at IS NOT NULL
        GROUP BY 1
        ORDER BY 1 ASC
    """
    return conn.execute(sql, params).df()


def get_skill_trends(
    conn: duckdb.DuckDBPyConnection,
    *,
    skill_column: str = "programming_languages",
    top_n: int = 6,
    filters: MarketFilters | None = None,
    bucket: str = "week",
) -> pd.DataFrame:
    """Track posting counts of the top N skills across posted_at periods."""
    if skill_column not in ALLOWED_SKILL_COLUMNS:
        raise ValueError(f"Unsupported skill column: {skill_column}")
    if bucket not in _ALLOWED_TREND_BUCKETS:
        raise ValueError(f"Unsupported trend bucket: {bucket}")

    where_sql, params = _build_where_clause(filters)
    sql = f"""
        WITH filtered AS (
            SELECT
                c.job_uid,
                DATE_TRUNC('{bucket}', c.posted_at)::DATE AS period_start,
                e.{skill_column} AS skills
            FROM clean_jobs c
            INNER JOIN extracted_jobs e ON c.job_uid = e.job_uid
            WHERE {where_sql}
              AND c.posted_at IS NOT NULL
        ),
        exploded AS (
            SELECT DISTINCT job_uid, period_start, UNNEST(skills) AS skill
            FROM filtered
            WHERE skills IS NOT NULL
        ),
        top_skills AS (
            SELECT skill
            FROM exploded
            WHERE skill IS NOT NULL AND TRIM(skill) != ''
            GROUP BY skill
            ORDER BY COUNT(*) DESC, skill ASC
            LIMIT ?
        )
        SELECT
            e.period_start,
            e.skill,
            COUNT(*) AS job_count
        FROM exploded e
        INNER JOIN top_skills t ON e.skill = t.skill
        GROUP BY 1, 2
        ORDER BY 1 ASC, 2 ASC
    """
    return conn.execute(sql, [*params, top_n]).df()
