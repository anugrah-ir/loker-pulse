"""Resume gap analyzer page comparing user skills against live market demand."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from loker_pulse.analytics.queries import MarketFilters, get_filter_options
from loker_pulse.analytics.resume import (
    analyze_resume_gap,
    extract_skills_from_text,
    extract_text_from_upload,
    get_known_market_skills,
)
from loker_pulse.config import get_settings
from loker_pulse.db import get_connection
from loker_pulse.ingestion.scraper import sanitize_http_url
from loker_pulse.pipeline import get_pipeline_manager


def _format_idr(amount: int | float | None) -> str:
    if amount is None or pd.isna(amount):
        return "N/A"
    return f"Rp {int(round(amount)):,}".replace(",", ".")


def _format_idr_delta(amount: int | float | None) -> str:
    if amount is None or pd.isna(amount):
        return "N/A"
    val = int(round(amount))
    sign = "+" if val > 0 else ""
    return f"{sign}Rp {val:,}".replace(",", ".")


@contextmanager
def _open_read_conn(db_path_str: str) -> Iterator[duckdb.DuckDBPyConnection]:
    try:
        with get_connection(db_path_str, read_only=True) as conn:
            yield conn
    except duckdb.ConnectionException:
        with get_connection(db_path_str, read_only=False) as conn:
            yield conn


def _cache_token(db_path: Path, data_version: int) -> tuple[str, int, int]:
    resolved = db_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns if resolved.exists() else 0
    return (str(resolved), data_version, mtime_ns)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _load_options_and_skills(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    exclude_other_roles: bool,
) -> tuple[dict[str, list[str]], list[str]]:
    with _open_read_conn(db_path_str) as conn:
        return (
            get_filter_options(conn, exclude_other_roles=exclude_other_roles),
            get_known_market_skills(conn),
        )


@st.cache_data(ttl=60, max_entries=64, show_spinner=False)
def _run_gap_analysis(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    skills: tuple[str, ...],
    filters: MarketFilters,
) -> dict[str, object]:
    with _open_read_conn(db_path_str) as conn:
        return analyze_resume_gap(conn, skills, filters=filters, top_missing=15, top_jobs=25)


st.title("Resume matcher", icon=":material/description:", anchor=False)
st.caption(
    "Upload a Markdown/text resume (or PDF if `pypdf` is installed), paste your bio, or pick "
    "skills to see skill gaps, ATS keywords, salary lift, and best-matching roles."
)

settings = get_settings()
db_path = settings.db_path
manager = get_pipeline_manager(db_path)
token = _cache_token(db_path, manager.get_data_version())

with st.sidebar:
    st.header("Target market")
    exclude_other = st.toggle(
        "Hide non-SWE ('Other') roles",
        value=True,
        key="resume_exclude_other",
    )
    options, known_skills = _load_options_and_skills(*token, exclude_other_roles=exclude_other)
    target_roles = st.multiselect("Target role", options["role_category"], key="resume_roles")
    target_seniority = st.multiselect(
        "Target seniority",
        options["seniority"],
        key="resume_seniority",
    )
    target_cities = st.multiselect("Target city", options["city_normalized"], key="resume_cities")

if not known_skills:
    st.info(
        "No extracted job listings are available yet. Load demo data or run the extraction "
        "pipeline first.",
        title="No market skills loaded",
        icon=":material/info:",
    )
    st.page_link("app_pages/pipeline.py", label="Open data pipeline", icon=":material/sync:")
    st.stop()

input_col, upload_col = st.columns([2, 1])
with input_col:
    pasted_text = st.text_area(
        "Paste resume text or skill summary",
        placeholder="e.g., 4 years building Go, PostgreSQL, Docker, Kubernetes, and REST APIs...",
        height=140,
        key="resume_pasted_text",
    )
with upload_col:
    uploaded = st.file_uploader(
        "Upload resume (.md, .txt, or .pdf)",
        type=["md", "markdown", "txt", "pdf"],
        key="resume_file_upload",
    )

uploaded_text = ""
if uploaded is not None:
    try:
        uploaded_text = extract_text_from_upload(uploaded.name, uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc), title="Resume upload error")

combined_text = f"{uploaded_text}\n{pasted_text}".strip()
detected_skills = extract_skills_from_text(combined_text, known_skills=known_skills)

manual_skills = st.multiselect(
    "Add or override your skills manually",
    options=known_skills,
    help="Combined with any skills automatically detected from your uploaded or pasted text.",
    key="resume_manual_skills",
)

active_skills = sorted({*detected_skills, *manual_skills})
if not active_skills:
    st.info(
        "Paste resume text, upload a `.md`/`.txt` resume, or pick skills above to run the "
        "gap analysis.",
        title="Add your skills to compare",
        icon=":material/info:",
    )
    st.stop()

filters = MarketFilters(
    role_categories=tuple(target_roles) if target_roles else None,
    seniorities=tuple(target_seniority) if target_seniority else None,
    cities=tuple(target_cities) if target_cities else None,
    exclude_other_roles=exclude_other,
)
report = _run_gap_analysis(*token, skills=tuple(active_skills), filters=filters)

if report["matched_job_count"] == 0:
    st.warning(
        "No extracted job listings match the selected target filters. "
        "Try clearing one or more sidebar filters.",
        title="No matching extracted jobs",
    )
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Jobs analyzed", f"{report['matched_job_count']:,}", border=True, height="stretch")
m2.metric("Detected skills", f"{len(active_skills):,}", border=True, height="stretch")
m3.metric(
    "Avg skill coverage",
    f"{report['avg_skill_coverage_pct']:.1f}%",
    border=True,
    height="stretch",
)
m4.metric(
    "Best job match",
    f"{report['best_match_pct']:.1f}%",
    border=True,
    height="stretch",
)

st.caption(
    f"Matched skills ({len(active_skills)}): {', '.join(active_skills)} · "
    f"Baseline median salary: {_format_idr(report['baseline_median_salary_idr'])}"
)

missing_df: pd.DataFrame = report["missing_skills"]  # type: ignore[assignment]
ats_df: pd.DataFrame = report["missing_ats_keywords"]  # type: ignore[assignment]
jobs_df: pd.DataFrame = report["matched_jobs"]  # type: ignore[assignment]

left_col, right_col = st.columns(2)
with left_col:
    st.subheader("Top missing high-demand skills")
    if missing_df.empty:
        st.caption("No missing technical skills across matching postings.")
    else:
        chart_df = missing_df.sort_values(by=["job_count", "skill"], ascending=[True, False])
        fig = px.bar(
            chart_df,
            x="job_count",
            y="skill",
            orientation="h",
            text="demand_pct",
            labels={"job_count": "Matching postings", "skill": ""},
            color_discrete_sequence=["#EF4444"],
        )
        fig.update_traces(texttemplate="%{x} (%{text}%)", textposition="outside", cliponaxis=False)
        fig.update_layout(height=max(260, 28 * len(chart_df) + 60), margin={"l": 10, "r": 50})
        st.plotly_chart(
            fig,
            alt="Missing technical skills appearing most frequently in matching job postings",
        )
        display_missing = missing_df.copy()
        display_missing["Median w/ skill"] = display_missing["median_salary_with_idr"].map(
            _format_idr
        )
        display_missing["Est. salary lift"] = display_missing["salary_lift_idr"].map(
            _format_idr_delta
        )
        st.dataframe(
            display_missing[
                ["skill", "job_count", "demand_pct", "Median w/ skill", "Est. salary lift"]
            ].rename(
                columns={
                    "skill": "Skill",
                    "job_count": "Postings",
                    "demand_pct": "Share (%)",
                }
            ),
            hide_index=True,
            alt="Missing skills ranked by job demand with estimated monthly IDR salary lift",
        )

with right_col:
    st.subheader("Missing ATS resume keywords")
    if ats_df.empty:
        st.caption("Your skills already cover the extracted ATS keywords.")
    else:
        st.dataframe(
            ats_df.rename(
                columns={
                    "skill": "Keyword",
                    "job_count": "Postings",
                    "demand_pct": "Share (%)",
                }
            ),
            hide_index=True,
            alt="High-frequency ATS keywords missing from your skill profile",
        )

st.subheader("Best-matching open postings")
if not jobs_df.empty:
    display_jobs = jobs_df.copy()
    display_jobs["Salary range"] = display_jobs.apply(
        lambda row: (
            f"{_format_idr(row['salary_min_idr_mo'])} – {_format_idr(row['salary_max_idr_mo'])}"
            if pd.notna(row["salary_min_idr_mo"]) or pd.notna(row["salary_max_idr_mo"])
            else "Not disclosed"
        ),
        axis=1,
    )
    display_jobs["url"] = display_jobs["url"].apply(
        lambda val: sanitize_http_url(val) if pd.notna(val) else None
    )
    st.dataframe(
        display_jobs[
            [
                "match_score_pct",
                "title",
                "company",
                "city",
                "seniority",
                "work_mode",
                "Salary range",
                "matched_skills",
                "missing_skills",
                "url",
            ]
        ],
        hide_index=True,
        alt="Job postings ranked by technical skill overlap with your resume",
        column_config={
            "match_score_pct": st.column_config.ProgressColumn(
                "Match",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "title": "Job title",
            "company": "Company",
            "city": "City",
            "seniority": "Seniority",
            "work_mode": "Work mode",
            "matched_skills": "Matched",
            "missing_skills": "Missing",
            "url": st.column_config.LinkColumn("Posting", display_text="Open"),
        },
    )
