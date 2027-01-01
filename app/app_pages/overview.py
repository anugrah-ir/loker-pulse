"""Market overview dashboard page for LokerPulse."""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from loker_pulse.analytics.queries import (
    MarketFilters,
    get_categorical_distribution,
    get_date_bounds,
    get_filter_options,
    get_market_trends,
    get_salary_benchmarks,
    get_salary_samples,
    get_skill_cooccurrence,
    get_skill_trends,
    get_summary_kpis,
    get_top_skills,
    search_job_listings,
)
from loker_pulse.config import get_settings
from loker_pulse.db import get_connection
from loker_pulse.ingestion.scraper import sanitize_http_url
from loker_pulse.pipeline import PipelineBusyError, get_pipeline_manager


@contextmanager
def _open_read_conn(db_path_str: str) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open DuckDB read-only, falling back to read-write if a worker holds a RW connection."""
    try:
        with get_connection(db_path_str, read_only=True) as conn:
            yield conn
    except duckdb.ConnectionException:
        with get_connection(db_path_str, read_only=False) as conn:
            yield conn


def _db_cache_token(db_path: Path, data_version: int) -> tuple[str, int, int]:
    resolved = db_path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns if resolved.exists() else 0
    return (str(resolved), data_version, mtime_ns)


@st.cache_data(ttl=60, max_entries=64, show_spinner=False)
def _load_summary_kpis(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    filters: MarketFilters | None = None,
) -> dict[str, object]:
    with _open_read_conn(db_path_str) as conn:
        return get_summary_kpis(conn, filters=filters)


@st.cache_data(ttl=60, max_entries=64, show_spinner=False)
def _load_filter_options(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    exclude_other_roles: bool,
) -> dict[str, list[str]]:
    with _open_read_conn(db_path_str) as conn:
        return get_filter_options(conn, exclude_other_roles=exclude_other_roles)


@st.cache_data(ttl=60, max_entries=128, show_spinner=False)
def _load_top_skills(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    skill_column: str,
    limit: int,
    filters: MarketFilters,
) -> pd.DataFrame:
    with _open_read_conn(db_path_str) as conn:
        return get_top_skills(conn, skill_column=skill_column, limit=limit, filters=filters)


@st.cache_data(ttl=60, max_entries=128, show_spinner=False)
def _load_categorical(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    column: str,
    filters: MarketFilters,
) -> pd.DataFrame:
    with _open_read_conn(db_path_str) as conn:
        return get_categorical_distribution(conn, column, filters=filters)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _load_cooccurrence(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    top_n: int,
    filters: MarketFilters,
) -> pd.DataFrame:
    with _open_read_conn(db_path_str) as conn:
        return get_skill_cooccurrence(conn, top_n=top_n, filters=filters)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _load_salary_data(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    group_col: str,
    filters: MarketFilters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    with _open_read_conn(db_path_str) as conn:
        return (
            get_salary_samples(conn, filters=filters),
            get_salary_benchmarks(conn, group_by=group_col, filters=filters),
        )


@st.cache_data(ttl=60, max_entries=64, show_spinner=False)
def _load_date_bounds(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
) -> tuple[date | None, date | None]:
    with _open_read_conn(db_path_str) as conn:
        return get_date_bounds(conn)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _load_trends(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    bucket: str,
    skill_column: str,
    filters: MarketFilters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    with _open_read_conn(db_path_str) as conn:
        return (
            get_market_trends(conn, filters=filters, bucket=bucket),
            get_skill_trends(
                conn,
                skill_column=skill_column,
                top_n=6,
                filters=filters,
                bucket=bucket,
            ),
        )


@st.cache_data(ttl=60, max_entries=64, show_spinner=False)
def _load_job_listings(
    db_path_str: str,
    data_version: int,
    mtime_ns: int,
    search_text: str,
    filters: MarketFilters,
    limit: int = 200,
) -> pd.DataFrame:
    with _open_read_conn(db_path_str) as conn:
        return search_job_listings(conn, search_text=search_text, filters=filters, limit=limit)


def _format_skill_list(vals: object) -> str:
    if isinstance(vals, (list, tuple)):
        return ", ".join(str(v) for v in vals if v)
    try:
        if hasattr(vals, "tolist"):
            return ", ".join(str(v) for v in vals.tolist() if v)
    except Exception:
        pass
    return ""


def _to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


@st.dialog("Job posting details", width="large")
def _show_job_detail_dialog(row: pd.Series) -> None:
    st.subheader(str(row.get("title") or "Untitled role"), anchor=False)
    company = row.get("company") or "Unspecified"
    city = row.get("city") or "Other"
    source = str(row.get("source") or "unknown").capitalize()
    st.caption(f"{company} · {city} · Source: {source} · Posted: {row.get('posted_at') or 'N/A'}")

    sal_text = (
        f"{_format_idr(row['salary_min_idr_mo'])} – {_format_idr(row['salary_max_idr_mo'])}"
        if pd.notna(row.get("salary_min_idr_mo")) or pd.notna(row.get("salary_max_idr_mo"))
        else "Not disclosed"
    )
    min_exp = row.get("min_years_exp")
    exp_text = f"{int(min_exp)}+ years" if pd.notna(min_exp) else "Not specified"
    deg_val = row.get("degree_required")
    deg_text = "Required" if bool(deg_val) and pd.notna(deg_val) else "Not required / unspecified"

    st.table(
        {
            "Role category": str(row.get("role_category") or "Unspecified"),
            "Seniority": str(row.get("seniority") or "Unspecified"),
            "Work mode": str(row.get("work_mode") or "Unspecified"),
            "Salary (IDR/mo)": sal_text,
            "Experience": exp_text,
            "English": str(row.get("english_proficiency") or "Not Mentioned"),
            "Degree": deg_text,
        },
        border="horizontal",
        width="content",
    )

    skill_groups = [
        ("Languages", _format_skill_list(row.get("programming_languages"))),
        ("Frameworks & libraries", _format_skill_list(row.get("frameworks_libraries"))),
        ("Databases", _format_skill_list(row.get("databases"))),
        ("Cloud & DevOps", _format_skill_list(row.get("cloud_devops_tools"))),
        ("Architecture", _format_skill_list(row.get("architecture_concepts"))),
        ("AI dev tools", _format_skill_list(row.get("ai_dev_tools"))),
        ("Soft skills", _format_skill_list(row.get("soft_skills"))),
        ("ATS keywords", _format_skill_list(row.get("ats_keywords"))),
    ]
    non_empty_skills = {k: v for k, v in skill_groups if v}
    if non_empty_skills:
        st.markdown("**Extracted skills & keywords**")
        st.table(non_empty_skills, border="horizontal", width="content")

    desc = str(row.get("description_clean") or "").strip()
    st.markdown("**Cleaned description**")
    st.text(desc if desc else "No description available.")

    safe_url = sanitize_http_url(row.get("url") if pd.notna(row.get("url")) else None)
    if safe_url:
        st.link_button(
            "Open original posting",
            safe_url,
            icon=":material/open_in_new:",
        )


def _format_idr(amount: int | float | None) -> str:
    if amount is None or pd.isna(amount):
        return "N/A"
    return f"Rp {int(round(amount)):,}".replace(",", ".")


def _render_skill_bar_chart(
    cache_token: tuple[str, int, int],
    *,
    skill_column: str,
    title: str,
    limit: int,
    filters: MarketFilters,
    color_hex: str,
    alt_text: str,
) -> None:
    df = _load_top_skills(*cache_token, skill_column=skill_column, limit=limit, filters=filters)
    st.subheader(title)
    if df.empty:
        st.caption("No extracted skills match the current filter selection.")
        return

    chart_df = df.sort_values(by=["job_count", "skill"], ascending=[True, False])
    fig = px.bar(
        chart_df,
        x="job_count",
        y="skill",
        orientation="h",
        text="share_pct",
        labels={"job_count": "Job postings", "skill": ""},
        color_discrete_sequence=[color_hex],
    )
    fig.update_traces(
        texttemplate="%{x} (%{text}%)",
        textposition="outside",
        cliponaxis=False,
    )
    fig.update_layout(
        margin={"l": 10, "r": 50, "t": 10, "b": 10},
        height=max(260, 28 * len(chart_df) + 60),
        yaxis={"categoryorder": "total ascending"},
    )
    st.plotly_chart(fig, alt=alt_text)


def _render_donut_chart(
    df: pd.DataFrame,
    *,
    title: str,
    alt_text: str,
) -> None:
    st.subheader(title)
    if df.empty:
        st.caption("No records available for the current filters.")
        return

    fig = px.pie(
        df,
        names="category",
        values="job_count",
        hole=0.45,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10}, height=320)
    st.plotly_chart(fig, alt=alt_text)


@st.fragment(run_every=3)
def _render_running_pipeline_banner() -> None:
    snapshot = manager.get_snapshot()
    if snapshot.status != "running":
        st.rerun()
    with st.container(border=True):
        st.info(
            f"{snapshot.message} ({int(snapshot.progress * 100)}% complete)",
            title=f"Pipeline running: {snapshot.operation.replace('_', ' ')}",
            icon=":material/sync:",
        )
        st.progress(snapshot.progress)
        st.page_link(
            "app_pages/pipeline.py",
            label="View progress and logs",
            icon=":material/sync:",
        )


st.title(
    "LokerPulse — Indonesian SWE market intelligence",
    icon=":material/analytics:",
    anchor=False,
)
st.caption(
    "Interactive labor market insights across Indonesian software engineering roles: "
    "skill demand, stack co-occurrence, salary percentiles, and ATS keywords."
)

settings = get_settings()
db_path = settings.db_path
manager = get_pipeline_manager(db_path)

if manager.is_running():
    _render_running_pipeline_banner()

def _clear_hidden_other_role() -> None:
    if st.session_state.get("filter_exclude_other", True):
        current = st.session_state.get("filter_roles")
        if current and "Other" in current:
            st.session_state["filter_roles"] = [r for r in current if r != "Other"]


cache_token = _db_cache_token(db_path, manager.get_data_version())
kpis_all = _load_summary_kpis(*cache_token)

if kpis_all["total_jobs"] == 0:
    st.info(
        "Your database is ready, but it contains no cleaned job listings yet. "
        "Load sample data to explore immediately or run the full scraper from "
        "the Data pipeline page.",
        title="No job listings loaded yet",
        icon=":material/info:",
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            "Load demo data (150 jobs)",
            type="primary",
            icon=":material/science:",
            key="overview_load_demo_btn",
            disabled=manager.is_running(),
        ):
            try:
                with st.spinner("Loading 150 synthetic demo jobs..."):
                    manager.start_seed_demo(count=150)
                    snap = manager.wait(timeout=30)
                if snap.status == "failed":
                    st.error(
                        snap.error or "Failed to load demo data.",
                        title="Demo seeding failed",
                    )
                else:
                    st.cache_data.clear()
                    st.rerun()
            except PipelineBusyError as exc:
                st.warning(str(exc), title="Pipeline busy")

        if st.button(
            "Open data pipeline",
            icon=":material/sync:",
            key="overview_open_pipeline_btn",
        ):
            st.switch_page("app_pages/pipeline.py")
    st.stop()

with st.sidebar:
    st.header("Market filters")
    exclude_other_roles = st.toggle(
        "Hide non-SWE ('Other') roles",
        value=True,
        help=(
            "Excludes postings flagged as non-software during cleaning and "
            "listings extracted under the 'Other' role category."
        ),
        on_change=_clear_hidden_other_role,
        key="filter_exclude_other",
    )
    options = _load_filter_options(*cache_token, exclude_other_roles=exclude_other_roles)
    selected_roles = st.multiselect(
        "Role category",
        options["role_category"],
        key="filter_roles",
    )
    selected_seniority = st.multiselect(
        "Seniority",
        options["seniority"],
        key="filter_seniority",
    )
    selected_work_modes = st.multiselect(
        "Work mode",
        options["work_mode"],
        key="filter_work_modes",
    )
    selected_cities = st.multiselect(
        "City",
        options["city_normalized"],
        key="filter_cities",
    )
    selected_sources = st.multiselect(
        "Source portal",
        options["source"],
        key="filter_sources",
    )
    salary_only = st.toggle(
        "Disclosed salary only",
        value=False,
        key="filter_salary_only",
    )
    min_date, max_date = _load_date_bounds(*cache_token)
    posted_after: date | None = None
    posted_before: date | None = None
    if min_date is not None and max_date is not None:
        date_selection = st.date_input(
            "Posted date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="filter_date_range",
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            posted_after, posted_before = date_selection
        elif isinstance(date_selection, date):
            posted_after = date_selection
    st.divider()
    st.page_link(
        "app_pages/pipeline.py",
        label="Manage data pipeline",
        icon=":material/sync:",
    )
    if st.button(
        "Refresh data",
        icon=":material/refresh:",
        width="stretch",
        key="overview_refresh_btn",
    ):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Database: `{db_path}`")

filters = MarketFilters(
    role_categories=tuple(selected_roles) if selected_roles else None,
    seniorities=tuple(selected_seniority) if selected_seniority else None,
    work_modes=tuple(selected_work_modes) if selected_work_modes else None,
    cities=tuple(selected_cities) if selected_cities else None,
    sources=tuple(selected_sources) if selected_sources else None,
    exclude_other_roles=exclude_other_roles,
    salary_only=salary_only,
    posted_after=posted_after,
    posted_before=posted_before,
)

kpis = _load_summary_kpis(*cache_token, filters=filters)
if kpis["total_jobs"] == 0:
    st.warning(
        "No job postings match the selected sidebar filters. "
        "Clear one or more filters to view results.",
        title="No matching jobs",
    )
    st.stop()

if int(kpis["extracted_jobs"]) < int(kpis["total_jobs"]):
    unextracted = int(kpis["total_jobs"]) - int(kpis["extracted_jobs"])
    st.info(
        f"**{kpis['extracted_jobs']:,} of {kpis['total_jobs']:,}** matching clean listings "
        f"have extracted skill attributes ({unextracted:,} unextracted). Skill charts and "
        "work-mode shares reflect extracted postings only.",
        title="Partial extraction coverage",
        icon=":material/info:",
    )

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Market overview",
        "Tech stack demand",
        "Stack co-occurrence",
        "Salary benchmark",
        "Resume & ATS explorer",
        "Market trends",
    ],
    on_change="rerun",
    key="overview_tabs",
)

if tab1.open:
    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Total unique jobs",
            f"{kpis['total_jobs']:,}",
            help=(
                f"{kpis['extracted_jobs']:,} of {kpis['total_jobs']:,} matching postings "
                "have LLM-extracted skills and attributes."
            ),
            border=True,
            height="stretch",
        )
        col2.metric(
            "Jobs with salary",
            f"{kpis['jobs_with_salary']:,}",
            help=(
                f"{kpis['jobs_with_salary']:,} of {kpis['total_jobs']:,} matching postings "
                "disclose a normalized monthly IDR salary."
            ),
            border=True,
            height="stretch",
        )
        col3.metric(
            "Median salary (IDR/mo)",
            _format_idr(kpis["median_salary_idr"]),
            help="Median midpoint across postings with disclosed monthly IDR salary ranges.",
            border=True,
            height="stretch",
        )
        remote_pct_label = (
            f"{kpis['remote_hybrid_pct']:.1f}%"
            if kpis["remote_hybrid_pct"] is not None
            else "N/A"
        )
        col4.metric(
            "Remote / hybrid share",
            remote_pct_label,
            help=(
                f"Based on {kpis['work_mode_known_jobs']:,} of {kpis['total_jobs']:,} "
                "matching postings that disclose Onsite, Hybrid, or Remote work mode."
            ),
            border=True,
            height="stretch",
        )

        role_df = _load_categorical(*cache_token, column="role_category", filters=filters)
        st.subheader("Role category distribution")
        if not role_df.empty:
            role_fig = px.bar(
                role_df.sort_values(by="job_count", ascending=True),
                x="job_count",
                y="category",
                orientation="h",
                text="job_count",
                labels={"job_count": "Unique postings", "category": "Role category"},
                color_discrete_sequence=["#2563EB"],
            )
            role_fig.update_traces(textposition="outside", cliponaxis=False)
            role_fig.update_layout(margin={"l": 10, "r": 40, "t": 10, "b": 10}, height=360)
            st.plotly_chart(
                role_fig,
                alt="Unique job posting counts broken down by software engineering role category",
            )

        left_col, right_col = st.columns(2)
        with left_col:
            work_df = _load_categorical(*cache_token, column="work_mode", filters=filters)
            _render_donut_chart(
                work_df,
                title="Work mode split",
                alt_text="Share of filtered job postings by remote, hybrid, or onsite work mode",
            )
        with right_col:
            eng_df = _load_categorical(
                *cache_token,
                column="english_proficiency",
                filters=filters,
            )
            _render_donut_chart(
                eng_df,
                title="English proficiency requirement",
                alt_text="Share of filtered job postings by stated English requirement",
            )

if tab2.open:
    with tab2:
        top_n_skills = st.slider(
            "Top skills per category",
            min_value=5,
            max_value=25,
            value=12,
            key="top_n_skills",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            _render_skill_bar_chart(
                cache_token,
                skill_column="programming_languages",
                title="Programming languages",
                limit=top_n_skills,
                filters=filters,
                color_hex="#0EA5E9",
                alt_text="Most requested programming languages across filtered job postings",
            )
            _render_skill_bar_chart(
                cache_token,
                skill_column="databases",
                title="Databases & storage",
                limit=top_n_skills,
                filters=filters,
                color_hex="#10B981",
                alt_text="Most requested databases and storage systems in filtered postings",
            )
        with col_b:
            _render_skill_bar_chart(
                cache_token,
                skill_column="frameworks_libraries",
                title="Frameworks & libraries",
                limit=top_n_skills,
                filters=filters,
                color_hex="#6366F1",
                alt_text="Most requested frameworks and libraries across filtered job postings",
            )
            _render_skill_bar_chart(
                cache_token,
                skill_column="cloud_devops_tools",
                title="Cloud & DevOps tools",
                limit=top_n_skills,
                filters=filters,
                color_hex="#F59E0B",
                alt_text="Most requested cloud and DevOps tools across filtered job postings",
            )
        _render_skill_bar_chart(
            cache_token,
            skill_column="ai_dev_tools",
            title="AI developer tools",
            limit=top_n_skills,
            filters=filters,
            color_hex="#EC4899",
            alt_text="Most requested AI developer tools across filtered job postings",
        )

if tab3.open:
    with tab3:
        st.subheader("Tech stack co-occurrence heatmap")
        st.caption(
            "Shows how often top technical skills appear together within the same job posting."
        )
        cooc_top_n = st.slider(
            "Matrix size (top N skills)",
            min_value=6,
            max_value=20,
            value=15,
            key="cooc_top_n",
        )
        matrix = _load_cooccurrence(*cache_token, top_n=cooc_top_n, filters=filters)
        if matrix.empty:
            st.info("Not enough extracted technical skills to build a co-occurrence matrix.")
        else:
            heatmap = px.imshow(
                matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                labels={"x": "Skill", "y": "Skill", "color": "Shared postings"},
            )
            heatmap.update_layout(height=580, margin={"l": 10, "r": 10, "t": 20, "b": 10})
            st.plotly_chart(
                heatmap,
                alt="Pairwise co-occurrence counts among the most demanded technical skills",
            )

if tab4.open:
    with tab4:
        st.subheader("Monthly IDR salary benchmarks")
        st.info(
            f"Sample size: **{kpis['jobs_with_salary']}** of **{kpis['total_jobs']}** "
            "filtered postings disclose normalized monthly IDR salary ranges. "
            "Groups with small sample counts should be interpreted cautiously.",
            title="Salary sample coverage",
        )

        group_label_map = {
            "Role category": "role_category",
            "Seniority": "seniority",
            "Work mode": "work_mode",
        }
        selected_group_label = st.selectbox(
            "Group salaries by",
            options=list(group_label_map.keys()),
            index=0,
            key="salary_group_by",
        )
        group_col = group_label_map[selected_group_label]

        samples_df, bench_df = _load_salary_data(*cache_token, group_col=group_col, filters=filters)

        if samples_df.empty or bench_df.empty:
            st.warning("No disclosed salary records match the current filter selection.")
        else:
            box_fig = px.box(
                samples_df,
                x=group_col,
                y="salary_midpoint_idr",
                points="outliers",
                labels={
                    group_col: selected_group_label,
                    "salary_midpoint_idr": "Monthly salary midpoint (IDR)",
                },
                color=group_col,
            )
            box_fig.update_layout(showlegend=False, height=420)
            st.plotly_chart(
                box_fig,
                alt=f"Monthly IDR salary midpoint distribution grouped by {selected_group_label}",
            )

            display_bench = bench_df.copy()
            display_bench["P25 (IDR/mo)"] = display_bench["p25_idr"].map(_format_idr)
            display_bench["Median (IDR/mo)"] = display_bench["median_idr"].map(_format_idr)
            display_bench["P75 (IDR/mo)"] = display_bench["p75_idr"].map(_format_idr)
            display_bench = display_bench.rename(
                columns={"group_name": selected_group_label, "sample_count": "Sample size"}
            )[
                [
                    selected_group_label,
                    "Sample size",
                    "P25 (IDR/mo)",
                    "Median (IDR/mo)",
                    "P75 (IDR/mo)",
                ]
            ]
            st.dataframe(
                display_bench,
                hide_index=True,
                alt=f"Monthly IDR salary percentiles grouped by {selected_group_label}",
            )

if tab5.open:
    with tab5:
        kw_col, soft_col = st.columns(2)
        with kw_col:
            _render_skill_bar_chart(
                cache_token,
                skill_column="ats_keywords",
                title="Top ATS resume keywords",
                limit=15,
                filters=filters,
                color_hex="#8B5CF6",
                alt_text="Most frequent ATS resume keywords across filtered job postings",
            )
        with soft_col:
            _render_skill_bar_chart(
                cache_token,
                skill_column="soft_skills",
                title="Top soft skills",
                limit=15,
                filters=filters,
                color_hex="#14B8A6",
                alt_text="Most frequent soft skills across filtered job postings",
            )

        st.subheader("Job postings explorer")
        search_query = st.text_input(
            "Search postings across title, company, city, description, and all skills",
            placeholder="e.g., Go, Jakarta, Tailwind CSS, Kubernetes, React...",
            key="explorer_search",
        )
        listings_df = _load_job_listings(
            *cache_token,
            search_text=search_query,
            filters=filters,
            limit=200,
        )
        st.caption(f"Showing {len(listings_df)} matching postings (max 200).")
        if not listings_df.empty:
            table_df = listings_df.copy()
            table_df["Salary range"] = table_df.apply(
                lambda row: (
                    f"{_format_idr(row['salary_min_idr_mo'])} – "
                    f"{_format_idr(row['salary_max_idr_mo'])}"
                    if pd.notna(row["salary_min_idr_mo"]) or pd.notna(row["salary_max_idr_mo"])
                    else "Not disclosed"
                ),
                axis=1,
            )
            table_df["ATS keywords"] = table_df["ats_keywords"].apply(_format_skill_list)
            table_df["url"] = table_df["url"].apply(
                lambda val: sanitize_http_url(val) if pd.notna(val) else None
            )
            table_df["details"] = ":material/visibility: View"

            export_df = table_df[
                [
                    "title",
                    "company",
                    "city",
                    "source",
                    "role_category",
                    "seniority",
                    "work_mode",
                    "salary_min_idr_mo",
                    "salary_max_idr_mo",
                    "english_proficiency",
                    "posted_at",
                    "ATS keywords",
                    "url",
                ]
            ].copy()
            with st.container(horizontal=True, vertical_alignment="center"):
                st.download_button(
                    "Download CSV",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name="loker_pulse_jobs.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="explorer_download_csv",
                )
                st.download_button(
                    "Download Parquet",
                    data=_to_parquet_bytes(export_df),
                    file_name="loker_pulse_jobs.parquet",
                    mime="application/octet-stream",
                    icon=":material/download:",
                    key="explorer_download_parquet",
                )

            display_cols = [
                "details",
                "title",
                "company",
                "city",
                "role_category",
                "seniority",
                "work_mode",
                "Salary range",
                "ATS keywords",
                "posted_at",
                "url",
            ]
            st.dataframe(
                table_df[display_cols],
                hide_index=True,
                alt="Filtered Indonesian software engineering job postings",
                column_config={
                    "details": st.column_config.ButtonColumn(
                        "Details",
                        on_click=lambda: None,
                        key="explorer_detail_action",
                        width="small",
                    ),
                    "title": "Job title",
                    "company": "Company",
                    "city": "City",
                    "role_category": "Role",
                    "seniority": "Seniority",
                    "work_mode": "Work mode",
                    "posted_at": "Posted",
                    "url": st.column_config.LinkColumn("Posting", display_text="Open"),
                },
            )
            detail_click = st.session_state.get("explorer_detail_action")
            if detail_click is not None:
                row_idx = int(detail_click["row"])
                if 0 <= row_idx < len(table_df):
                    _show_job_detail_dialog(table_df.iloc[row_idx])

if tab6.open:
    with tab6:
        st.subheader("Market trends over time")
        st.caption("Tracks posting volume, median salary, and top skills by posting date.")
        ctrl_col1, ctrl_col2 = st.columns(2, vertical_alignment="bottom")
        with ctrl_col1:
            trend_bucket_label = st.segmented_control(
                "Time bucket",
                options=["Daily", "Weekly", "Monthly"],
                default="Weekly",
                key="trends_bucket",
            )
        bucket_val = {"Daily": "day", "Weekly": "week", "Monthly": "month"}.get(
            trend_bucket_label or "Weekly",
            "week",
        )
        with ctrl_col2:
            trend_skill_map = {
                "Programming languages": "programming_languages",
                "Frameworks & libraries": "frameworks_libraries",
                "Databases": "databases",
                "Cloud & DevOps tools": "cloud_devops_tools",
            }
            trend_skill_label = st.selectbox(
                "Skill category",
                options=list(trend_skill_map.keys()),
                key="trends_skill_col",
            )
        market_trend_df, skill_trend_df = _load_trends(
            *cache_token,
            bucket=bucket_val,
            skill_column=trend_skill_map[trend_skill_label],
            filters=filters,
        )
        if market_trend_df.empty:
            st.info("No postings with dates match the current filters.")
        else:
            vol_col, sal_col = st.columns(2)
            with vol_col:
                vol_fig = px.bar(
                    market_trend_df,
                    x="period_start",
                    y="job_count",
                    labels={"period_start": "Period", "job_count": "Postings"},
                    color_discrete_sequence=["#2563EB"],
                    title="Posting volume",
                )
                vol_fig.update_layout(height=320, margin={"l": 10, "r": 10, "t": 40, "b": 10})
                st.plotly_chart(
                    vol_fig,
                    alt="Number of job postings over time grouped by selected period",
                )
            with sal_col:
                sal_trend_df = market_trend_df.dropna(subset=["median_salary_idr"])
                if sal_trend_df.empty:
                    st.caption("No disclosed salaries in the selected range.")
                else:
                    sal_fig = px.line(
                        sal_trend_df,
                        x="period_start",
                        y="median_salary_idr",
                        markers=True,
                        labels={
                            "period_start": "Period",
                            "median_salary_idr": "Median salary (IDR/mo)",
                        },
                        title="Median monthly salary (IDR)",
                    )
                    sal_fig.update_layout(height=320, margin={"l": 10, "r": 10, "t": 40, "b": 10})
                    st.plotly_chart(
                        sal_fig,
                        alt="Median monthly IDR salary trend across selected posting periods",
                    )

            st.subheader(f"Top {trend_skill_label.lower()} over time")
            if skill_trend_df.empty:
                st.caption("No extracted skills available for trend plotting.")
            else:
                sk_fig = px.line(
                    skill_trend_df,
                    x="period_start",
                    y="job_count",
                    color="skill",
                    markers=True,
                    labels={"period_start": "Period", "job_count": "Postings", "skill": "Skill"},
                )
                sk_fig.update_layout(height=360, margin={"l": 10, "r": 10, "t": 10, "b": 10})
                st.plotly_chart(
                    sk_fig,
                    alt=f"Posting counts over time for top {trend_skill_label.lower()}",
                )
