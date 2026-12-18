"""Interactive Streamlit + Plotly market intelligence dashboard for LokerPulse."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from loker_pulse.analytics.queries import (
    MarketFilters,
    get_categorical_distribution,
    get_filter_options,
    get_salary_benchmarks,
    get_salary_samples,
    get_skill_cooccurrence,
    get_summary_kpis,
    get_top_skills,
    search_job_listings,
)
from loker_pulse.config import get_settings
from loker_pulse.db import get_connection


def _format_idr(amount: int | float | None) -> str:
    if amount is None or pd.isna(amount):
        return "N/A"
    return f"Rp {int(round(amount)):,}".replace(",", ".")


def _database_has_tables(db_path: Path) -> bool:
    if not db_path.exists():
        return False
    with get_connection(db_path, read_only=True) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        return {"clean_jobs", "extracted_jobs"}.issubset(tables)


def _render_skill_bar_chart(
    conn: duckdb.DuckDBPyConnection,
    *,
    skill_column: str,
    title: str,
    limit: int,
    filters: MarketFilters,
    color_hex: str,
) -> None:
    df = get_top_skills(conn, skill_column=skill_column, limit=limit, filters=filters)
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
        labels={"job_count": "Job Postings", "skill": ""},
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
    st.plotly_chart(fig)


def _render_donut_chart(
    df: pd.DataFrame,
    *,
    title: str,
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
    st.plotly_chart(fig)


def main() -> None:
    """Render the LokerPulse interactive Streamlit dashboard."""
    st.set_page_config(
        page_title="LokerPulse — Indonesia Tech Job Market Intelligence",
        page_icon="📊",
        layout="wide",
    )

    st.title("LokerPulse — Indonesian SWE Market Intelligence")
    st.caption(
        "Interactive labor market insights across Indonesian software engineering roles: "
        "skill demand, stack co-occurrence, salary percentiles, and ATS keywords."
    )

    settings = get_settings()
    db_path = settings.db_path

    if not _database_has_tables(db_path):
        st.info(
            f"Database not initialized or missing at `{db_path}`. "
            "Run `loker-pulse init-db` followed by `loker-pulse seed-demo --count 100` "
            "(or `loker-pulse run-all`) to populate data."
        )
        st.stop()

    with get_connection(db_path, read_only=True) as conn:
        options = get_filter_options(conn)
        kpis_all = get_summary_kpis(conn)

        if kpis_all["total_jobs"] == 0:
            st.warning(
                "The database is initialized but contains 0 cleaned job listings. "
                "Run `loker-pulse seed-demo --count 100` or `loker-pulse run-all`."
            )
            st.stop()

        with st.sidebar:
            st.header("Market Filters")
            selected_roles = st.multiselect("Role Category", options["role_category"])
            selected_seniority = st.multiselect("Seniority", options["seniority"])
            selected_work_modes = st.multiselect("Work Mode", options["work_mode"])
            selected_cities = st.multiselect("City", options["city_normalized"])
            selected_sources = st.multiselect("Source Portal", options["source"])
            st.divider()
            st.caption(f"Database: `{db_path}`")

        filters = MarketFilters(
            role_categories=selected_roles or None,
            seniorities=selected_seniority or None,
            work_modes=selected_work_modes or None,
            cities=selected_cities or None,
            sources=selected_sources or None,
        )

        kpis = get_summary_kpis(conn, filters=filters)
        if kpis["total_jobs"] == 0:
            st.warning("No job postings match the selected sidebar filters.")
            st.stop()

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "Market Overview",
                "Tech Stack Demand",
                "Stack Co-occurrence",
                "Salary Benchmark",
                "Resume & ATS Explorer",
            ]
        )

        with tab1:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Unique Jobs", f"{kpis['total_jobs']:,}")
            col2.metric("Jobs with Salary", f"{kpis['jobs_with_salary']:,}")
            col3.metric("Median Salary (IDR/mo)", _format_idr(kpis["median_salary_idr"]))
            col4.metric("Remote / Hybrid Share", f"{kpis['remote_hybrid_pct']:.1f}%")

            role_df = get_categorical_distribution(conn, "role_category", filters=filters)
            st.subheader("Role Category Distribution")
            if not role_df.empty:
                role_fig = px.bar(
                    role_df.sort_values(by="job_count", ascending=True),
                    x="job_count",
                    y="category",
                    orientation="h",
                    text="job_count",
                    labels={"job_count": "Unique Postings", "category": "Role Category"},
                    color_discrete_sequence=["#2563EB"],
                )
                role_fig.update_traces(textposition="outside", cliponaxis=False)
                role_fig.update_layout(margin={"l": 10, "r": 40, "t": 10, "b": 10}, height=360)
                st.plotly_chart(role_fig)

            left_col, right_col = st.columns(2)
            with left_col:
                work_df = get_categorical_distribution(conn, "work_mode", filters=filters)
                _render_donut_chart(work_df, title="Work Mode Split")
            with right_col:
                eng_df = get_categorical_distribution(
                    conn,
                    "english_proficiency",
                    filters=filters,
                )
                _render_donut_chart(eng_df, title="English Proficiency Requirement")

        with tab2:
            top_n_skills = st.slider("Top skills per category", min_value=5, max_value=25, value=12)
            col_a, col_b = st.columns(2)
            with col_a:
                _render_skill_bar_chart(
                    conn,
                    skill_column="programming_languages",
                    title="Programming Languages",
                    limit=top_n_skills,
                    filters=filters,
                    color_hex="#0EA5E9",
                )
                _render_skill_bar_chart(
                    conn,
                    skill_column="databases",
                    title="Databases & Storage",
                    limit=top_n_skills,
                    filters=filters,
                    color_hex="#10B981",
                )
            with col_b:
                _render_skill_bar_chart(
                    conn,
                    skill_column="frameworks_libraries",
                    title="Frameworks & Libraries",
                    limit=top_n_skills,
                    filters=filters,
                    color_hex="#6366F1",
                )
                _render_skill_bar_chart(
                    conn,
                    skill_column="cloud_devops_tools",
                    title="Cloud & DevOps Tools",
                    limit=top_n_skills,
                    filters=filters,
                    color_hex="#F59E0B",
                )
            _render_skill_bar_chart(
                conn,
                skill_column="ai_dev_tools",
                title="AI Developer Tools",
                limit=top_n_skills,
                filters=filters,
                color_hex="#EC4899",
            )

        with tab3:
            st.subheader("Tech Stack Co-occurrence Heatmap")
            st.caption(
                "Shows how often top technical skills appear together within the same job posting."
            )
            cooc_top_n = st.slider(
                "Matrix size (Top N skills)",
                min_value=6,
                max_value=20,
                value=15,
            )
            matrix = get_skill_cooccurrence(conn, top_n=cooc_top_n, filters=filters)
            if matrix.empty:
                st.info("Not enough extracted technical skills to build a co-occurrence matrix.")
            else:
                heatmap = px.imshow(
                    matrix,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="Blues",
                    labels={"x": "Skill", "y": "Skill", "color": "Shared Postings"},
                )
                heatmap.update_layout(height=580, margin={"l": 10, "r": 10, "t": 20, "b": 10})
                st.plotly_chart(heatmap)

        with tab4:
            st.subheader("Monthly IDR Salary Benchmarks")
            st.info(
                f"Sample size: **{kpis['jobs_with_salary']}** of **{kpis['total_jobs']}** "
                "filtered postings disclose normalized monthly IDR salary ranges. "
                "Groups with small sample counts should be interpreted cautiously."
            )

            group_label_map = {
                "Role Category": "role_category",
                "Seniority": "seniority",
                "Work Mode": "work_mode",
            }
            selected_group_label = st.selectbox(
                "Group salaries by",
                options=list(group_label_map.keys()),
                index=0,
            )
            group_col = group_label_map[selected_group_label]

            samples_df = get_salary_samples(conn, filters=filters)
            bench_df = get_salary_benchmarks(conn, group_by=group_col, filters=filters)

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
                        "salary_midpoint_idr": "Monthly Salary Midpoint (IDR)",
                    },
                    color=group_col,
                )
                box_fig.update_layout(showlegend=False, height=420)
                st.plotly_chart(box_fig)

                display_bench = bench_df.copy()
                display_bench["P25 (IDR/mo)"] = display_bench["p25_idr"].map(_format_idr)
                display_bench["Median (IDR/mo)"] = display_bench["median_idr"].map(_format_idr)
                display_bench["P75 (IDR/mo)"] = display_bench["p75_idr"].map(_format_idr)
                display_bench = display_bench.rename(
                    columns={"group_name": selected_group_label, "sample_count": "Sample Size"}
                )[
                    [
                        selected_group_label,
                        "Sample Size",
                        "P25 (IDR/mo)",
                        "Median (IDR/mo)",
                        "P75 (IDR/mo)",
                    ]
                ]
                st.dataframe(display_bench, hide_index=True)

        with tab5:
            kw_col, soft_col = st.columns(2)
            with kw_col:
                _render_skill_bar_chart(
                    conn,
                    skill_column="ats_keywords",
                    title="Top ATS Resume Keywords",
                    limit=15,
                    filters=filters,
                    color_hex="#8B5CF6",
                )
            with soft_col:
                _render_skill_bar_chart(
                    conn,
                    skill_column="soft_skills",
                    title="Top Soft Skills",
                    limit=15,
                    filters=filters,
                    color_hex="#14B8A6",
                )

            st.subheader("Job Postings Explorer")
            search_query = st.text_input(
                "Search postings by title, company, city, description, or ATS keyword",
                placeholder="e.g., Go, Jakarta, Kubernetes, React...",
            )
            listings_df = search_job_listings(
                conn,
                search_text=search_query,
                filters=filters,
                limit=200,
            )
            st.caption(f"Showing {len(listings_df)} matching postings (max 200).")
            if not listings_df.empty:
                table_df = listings_df.copy()
                table_df["Salary Range"] = table_df.apply(
                    lambda row: (
                        f"{_format_idr(row['salary_min_idr_mo'])} – "
                        f"{_format_idr(row['salary_max_idr_mo'])}"
                        if pd.notna(row["salary_min_idr_mo"]) or pd.notna(row["salary_max_idr_mo"])
                        else "Not Disclosed"
                    ),
                    axis=1,
                )
                table_df["ATS Keywords"] = table_df["ats_keywords"].apply(
                    lambda vals: ", ".join(vals) if isinstance(vals, (list, tuple)) else ""
                )
                display_cols = [
                    "title",
                    "company",
                    "city",
                    "role_category",
                    "seniority",
                    "work_mode",
                    "Salary Range",
                    "ATS Keywords",
                    "posted_at",
                    "url",
                ]
                st.dataframe(
                    table_df[display_cols],
                    hide_index=True,
                    column_config={
                        "title": "Job Title",
                        "company": "Company",
                        "city": "City",
                        "role_category": "Role",
                        "seniority": "Seniority",
                        "work_mode": "Work Mode",
                        "posted_at": "Posted",
                        "url": st.column_config.LinkColumn("Posting", display_text="Open"),
                    },
                )


if __name__ == "__main__":
    main()
