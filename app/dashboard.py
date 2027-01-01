"""Multipage Streamlit entrypoint for the LokerPulse web app."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from loker_pulse.config import get_settings
from loker_pulse.db import get_connection, init_schema

st.set_page_config(
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource(max_entries=16, show_spinner=False)
def _init_schema_once(db_path_str: str) -> str:
    with get_connection(db_path_str, read_only=False) as conn:
        init_schema(conn)
    return db_path_str


settings = get_settings()
_resolved_db = str(settings.db_path.resolve())
if not Path(_resolved_db).exists():
    _init_schema_once.clear()
_init_schema_once(_resolved_db)

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Market overview",
            icon=":material/analytics:",
            default=True,
            help=(
                "Explore Indonesian software engineering job trends, skill demand, "
                "tech stack co-occurrence, salary benchmarks, and ATS keywords."
            ),
        ),
        st.Page(
            "app_pages/resume.py",
            title="Resume matcher",
            icon=":material/description:",
            help=(
                "Compare your resume or skills against live Indonesian SWE demand to "
                "find skill gaps, missing ATS keywords, salary lift, and best-fit roles."
            ),
        ),
        st.Page(
            "app_pages/pipeline.py",
            title="Data pipeline",
            icon=":material/sync:",
            help=(
                "Scrape job boards, deduplicate listings, run LLM extraction, or load "
                "synthetic demo data directly from the browser."
            ),
        ),
    ],
    position="top",
)

page.run()
