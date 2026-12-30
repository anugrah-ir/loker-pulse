"""Multipage Streamlit entrypoint for the LokerPulse web app."""

from __future__ import annotations

import streamlit as st

from loker_pulse.config import get_settings
from loker_pulse.db import get_connection, init_schema

st.set_page_config(
    page_icon=":material/analytics:",
    layout="wide",
)

settings = get_settings()
with get_connection(settings.db_path, read_only=False) as _conn:
    init_schema(_conn)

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
