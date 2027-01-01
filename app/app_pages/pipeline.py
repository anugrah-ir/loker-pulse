"""Browser-based data pipeline management page for LokerPulse."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime
from typing import Literal

import streamlit as st

from loker_pulse.config import Settings, get_settings
from loker_pulse.db import (
    get_connection,
    get_database_stats,
    get_recent_pipeline_runs,
    init_schema,
    reset_failed_extractions,
)
from loker_pulse.ingestion.queries import DEFAULT_QUERIES, DEFAULT_SITES
from loker_pulse.pipeline import (
    PipelineBusyError,
    PipelineSnapshot,
    get_pipeline_manager,
    has_configured_api_key,
    resolve_runtime_settings,
)

_SITE_OPTIONS = ["linkedin", "indeed", "seek"]


def _format_timestamp(value: object) -> str:
    if value is None:
        return "Never"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value)[:16]


def _format_elapsed(snapshot: PipelineSnapshot) -> str:
    if snapshot.started_at is None:
        return "—"
    end = snapshot.finished_at or datetime.now(UTC)
    seconds = max(0, int((end - snapshot.started_at).total_seconds()))
    mins, secs = divmod(seconds, 60)
    return f"{mins}m {secs:02d}s" if mins else f"{secs}s"


def _parse_custom_queries(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _combine_queries(selected: list[str], custom_raw: str) -> list[str]:
    combined: list[str] = []
    seen: set[str] = set()
    for item in [*selected, *_parse_custom_queries(custom_raw)]:
        norm = item.lower()
        if norm not in seen:
            seen.add(norm)
            combined.append(item)
    return combined


_DEFAULT_MODEL_BY_PROVIDER: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
}


def _sync_default_model_for_provider(base_settings: Settings) -> None:
    provider = str(st.session_state.get("llm_override_provider", base_settings.llm_provider))
    if provider == base_settings.llm_provider:
        st.session_state["llm_override_model"] = base_settings.llm_model
    else:
        st.session_state["llm_override_model"] = _DEFAULT_MODEL_BY_PROVIDER.get(
            provider, base_settings.llm_model
        )


def _render_llm_override_inputs(
    base_settings: Settings,
    *,
    disabled: bool,
) -> Settings:
    with st.expander("Optional LLM overrides (in-memory, shared across extraction tabs)"):
        st.caption(
            "Leave API key blank to use the container environment or `.env` settings. "
            "Values entered here are never written to disk or logged, and keys are cleared "
            "after launching a run."
        )
        col_prov, col_model = st.columns(2)
        with col_prov:
            default_idx = 0 if base_settings.llm_provider == "gemini" else 1
            provider: Literal["gemini", "openai"] = st.selectbox(
                "LLM provider",
                options=["gemini", "openai"],
                index=default_idx,
                key="llm_override_provider",
                on_change=_sync_default_model_for_provider,
                args=(base_settings,),
                disabled=disabled,
            )
        with col_model:
            model_override = st.text_input(
                "Model name",
                value=base_settings.llm_model,
                key="llm_override_model",
                disabled=disabled,
            )
        col_key, col_delay = st.columns(2)
        with col_key:
            api_key_override = st.text_input(
                "API key override",
                type="password",
                placeholder="Optional: overrides env API key for this run",
                key="llm_override_api_key",
                disabled=disabled,
            )
        with col_delay:
            delay_override = st.number_input(
                "Delay between requests (seconds)",
                min_value=0.0,
                max_value=60.0,
                value=float(base_settings.llm_request_delay_sec),
                step=0.5,
                key="llm_override_delay",
                disabled=disabled,
            )

    return resolve_runtime_settings(
        base_settings,
        llm_provider=provider,
        llm_model=model_override,
        api_key=api_key_override,
        request_delay_sec=delay_override,
    )


def _render_summary_metrics(summary: dict[str, object]) -> None:
    if not summary:
        return
    if "scrape" in summary or "clean" in summary or "extract" in summary:
        cols = st.columns(3)
        scrape = summary.get("scrape")
        clean = summary.get("clean")
        extract = summary.get("extract")
        if isinstance(scrape, dict):
            cols[0].metric(
                "Scraped (new)",
                f"{scrape.get('inserted', 0):,}",
                border=True,
                height="stretch",
            )
        if isinstance(clean, dict):
            cols[1].metric(
                "Unique cleaned",
                f"{clean.get('kept_count', 0):,}",
                border=True,
                height="stretch",
            )
        if isinstance(extract, dict):
            cols[2].metric(
                "Extracted",
                f"{extract.get('extracted', 0):,}",
                border=True,
                height="stretch",
            )
        return

    items = list(summary.items())
    cols = st.columns(min(4, len(items)))
    for idx, (label, val) in enumerate(items[:4]):
        display_label = label.replace("_", " ").capitalize()
        cols[idx].metric(display_label, str(val), border=True, height="stretch")


def _render_status_panel(snapshot: PipelineSnapshot) -> None:
    op_label = snapshot.operation.replace("_", " ").capitalize()
    elapsed = _format_elapsed(snapshot)

    with st.container(border=True):
        header_left, header_right = st.columns([3, 1], vertical_alignment="center")
        with header_left:
            st.subheader("Pipeline status", anchor=False)
        with header_right:
            if snapshot.status == "running":
                if st.button(
                    "Stop run",
                    icon=":material/stop:",
                    type="secondary",
                    width="stretch",
                    key="pipeline_stop_btn",
                ):
                    manager.cancel()
                    st.rerun()
            elif snapshot.status in ("completed", "cancelled"):
                st.page_link(
                    "app_pages/overview.py",
                    label="View dashboard",
                    icon=":material/analytics:",
                )

        if snapshot.status == "idle":
            st.info(
                "No pipeline run has started in this session yet. "
                "Use one of the tabs below to scrape, clean, extract, or seed demo data.",
                title="Ready",
                icon=":material/info:",
            )
        elif snapshot.status == "running":
            st.info(
                f"{snapshot.message} (elapsed: {elapsed})",
                title=f"Running: {op_label}",
                icon=":material/sync:",
            )
            st.progress(snapshot.progress, text=f"{int(snapshot.progress * 100)}% complete")
        elif snapshot.status == "completed":
            st.success(
                f"{snapshot.message} (elapsed: {elapsed})",
                title=f"Completed: {op_label}",
                icon=":material/check_circle:",
            )
            _render_summary_metrics(snapshot.summary)
        elif snapshot.status == "cancelled":
            st.warning(
                f"{snapshot.message} (elapsed: {elapsed})",
                title=f"Cancelled: {op_label}",
                icon=":material/warning:",
            )
            _render_summary_metrics(snapshot.summary)
        elif snapshot.status == "failed":
            st.error(
                f"{snapshot.error or snapshot.message} (elapsed: {elapsed})",
                title=f"Failed: {op_label}",
                icon=":material/error:",
            )
            _render_summary_metrics(snapshot.summary)

        if snapshot.logs:
            with st.expander("Run logs", expanded=(snapshot.status == "running")):
                st.code("\n".join(snapshot.logs), language="text")


@st.fragment(run_every=2)
def _render_live_status_fragment() -> None:
    snap = manager.get_snapshot()
    if snap.status != "running":
        st.rerun()
    _render_status_panel(snap)


def _start_or_warn(action: object, *, clear_llm_keys: bool = False) -> None:
    try:
        action()  # type: ignore[operator]
        if clear_llm_keys:
            st.session_state["_clear_llm_api_keys"] = True
        st.rerun()
    except PipelineBusyError as exc:
        st.warning(str(exc), title="Pipeline busy")


if st.session_state.pop("_clear_llm_api_keys", False):
    for _key_name in ("llm_override_api_key", "all_llm_api_key", "extract_llm_api_key"):
        if _key_name in st.session_state:
            st.session_state[_key_name] = ""


st.title("Data pipeline", icon=":material/sync:", anchor=False)
st.caption(
    "Scrape Indonesian job boards, deduplicate listings, extract structured skills with an LLM, "
    "or load synthetic demo data — directly from your browser."
)

settings = get_settings()
db_path = settings.db_path
manager = get_pipeline_manager(db_path)

with get_connection(db_path, read_only=False) as conn:
    init_schema(conn)
    stats = get_database_stats(conn)

snapshot = manager.get_snapshot()
is_running = snapshot.status == "running"

stat_cols = st.columns(4)
stat_cols[0].metric("Raw listings", f"{stats['raw_count']:,}", border=True, height="stretch")
stat_cols[1].metric(
    "Unique clean jobs",
    f"{stats['unique_clean_count']:,}",
    border=True,
    height="stretch",
)
stat_cols[2].metric(
    "Extracted jobs",
    f"{stats['extracted_count']:,}",
    border=True,
    height="stretch",
)
stat_cols[3].metric(
    "Pending extraction",
    f"{stats['pending_extraction_count']:,}",
    border=True,
    height="stretch",
)

api_ready = has_configured_api_key(settings)
key_badge = (
    ":green-badge[:material/check_circle: API key configured]"
    if api_ready
    else ":orange-badge[:material/warning: API key missing]"
)
st.markdown(
    f"**LLM configuration:** `{settings.llm_provider}` / `{settings.llm_model}` {key_badge}"
)
st.caption(
    f"Last scraped: {_format_timestamp(stats['last_scraped_at'])} · "
    f"Last cleaned: {_format_timestamp(stats['last_cleaned_at'])} · "
    f"Last extracted: {_format_timestamp(stats['last_extracted_at'])} · "
    f"Non-SWE filtered: {stats['non_swe_count']:,} · "
    f"Failed: {stats['failed_extraction_count']:,} · "
    f"Dead-letter: {stats['dead_letter_count']:,} · "
    f"Database: `{db_path}`"
)

admin_token = settings.pipeline_admin_token.strip()
if admin_token:
    entered_token = st.text_input(
        "Pipeline admin passcode",
        type="password",
        help="Required to unlock pipeline controls when PIPELINE_ADMIN_TOKEN is configured.",
        key="pipeline_admin_token_input",
    )
    if not entered_token:
        st.info(
            "Pipeline controls are locked. Enter the configured admin passcode to run operations.",
            title="Admin passcode required",
            icon=":material/lock:",
        )
        st.stop()
    if not hmac.compare_digest(entered_token, admin_token):
        st.error(
            "Invalid admin passcode. Please try again.",
            title="Access denied",
            icon=":material/error:",
        )
        st.stop()

if stats["failed_extraction_count"] > 0 or stats["dead_letter_count"] > 0:
    if st.button(
        "Reset failed & dead-letter extractions",
        icon=":material/restart_alt:",
        key="pipeline_reset_failed_btn",
        disabled=is_running,
    ):
        with get_connection(db_path, read_only=False) as reset_conn:
            init_schema(reset_conn)
            reset_failed_extractions(reset_conn, include_dead_letter=True)
        st.rerun()

if is_running:
    _render_live_status_fragment()
else:
    _render_status_panel(snapshot)

st.subheader("Run pipeline operations", anchor=False)
runtime_llm_settings = _render_llm_override_inputs(settings, disabled=is_running)
if has_configured_api_key(runtime_llm_settings) != api_ready or (
    runtime_llm_settings.llm_provider != settings.llm_provider
    or runtime_llm_settings.llm_model != settings.llm_model
):
    eff_badge = (
        ":green-badge[:material/check_circle: Override API key active]"
        if has_configured_api_key(runtime_llm_settings)
        else ":orange-badge[:material/warning: API key missing for override]"
    )
    st.caption(
        f"Active override: `{runtime_llm_settings.llm_provider}` / "
        f"`{runtime_llm_settings.llm_model}` {eff_badge}"
    )
tab_all, tab_scrape, tab_clean, tab_extract, tab_demo = st.tabs(
    [
        "Full pipeline",
        "Scrape jobs",
        "Clean & deduplicate",
        "LLM extraction",
        "Demo data",
    ]
)

with tab_all:
    st.caption("Runs all three steps sequentially: scrape -> clean & deduplicate -> LLM extract.")
    with st.form("form_run_all"):
        all_sites = st.pills(
            "Job boards",
            options=_SITE_OPTIONS,
            default=DEFAULT_SITES,
            selection_mode="multi",
            key="all_sites",
            disabled=is_running,
        )
        all_queries = st.multiselect(
            "Role search queries",
            options=DEFAULT_QUERIES,
            default=DEFAULT_QUERIES,
            key="all_queries",
            disabled=is_running,
        )
        all_custom_queries = st.text_input(
            "Additional custom queries (comma-separated)",
            placeholder="e.g., Data Engineer, Go Developer",
            key="all_custom_queries",
            disabled=is_running,
        )
        pcol1, pcol2, pcol3, pcol4 = st.columns(4)
        all_results_per_query = pcol1.number_input(
            "Results per query",
            min_value=1,
            max_value=200,
            value=25,
            key="all_results_per_query",
            disabled=is_running,
        )
        all_hours_old = pcol2.number_input(
            "Max posting age (hours)",
            min_value=1,
            max_value=720,
            value=168,
            key="all_hours_old",
            disabled=is_running,
        )
        all_limit = pcol3.number_input(
            "Max jobs to extract",
            min_value=1,
            max_value=500,
            value=50,
            key="all_limit",
            disabled=is_running,
        )
        all_batch_size = pcol4.number_input(
            "Extraction batch size",
            min_value=1,
            max_value=50,
            value=10,
            key="all_batch_size",
            disabled=is_running,
        )
        all_opt1, all_opt2 = st.columns(2)
        all_max_workers = all_opt1.number_input(
            "Extraction concurrency",
            min_value=1,
            max_value=16,
            value=int(settings.llm_max_concurrency),
            key="all_max_workers",
            disabled=is_running,
        )
        all_include_non_swe = all_opt2.checkbox(
            "Include non-SWE roles",
            value=False,
            help="Also send postings flagged as non-SWE during cleaning to the LLM.",
            key="all_include_non_swe",
            disabled=is_running,
        )
        if not has_configured_api_key(runtime_llm_settings):
            st.warning(
                "No LLM API key is configured for the extract step. Set it in `.env`, "
                "container environment variables, or the override section above.",
                title="API key required for extraction",
            )
        submitted_all = st.form_submit_button(
            "Run full pipeline",
            type="primary",
            icon=":material/rocket_launch:",
            disabled=is_running,
        )
    if submitted_all:
        merged_queries = _combine_queries(list(all_queries), all_custom_queries)
        selected_sites = list(all_sites or [])
        if not selected_sites:
            st.error("Select at least one job board to scrape.", title="Missing job boards")
        elif not merged_queries:
            st.error("Provide at least one search query.", title="Missing search queries")
        else:
            _start_or_warn(
                lambda: manager.start_run_all(
                    sites=selected_sites,
                    queries=merged_queries,
                    results_per_query=int(all_results_per_query),
                    hours_old=int(all_hours_old),
                    limit=int(all_limit),
                    batch_size=int(all_batch_size),
                    max_workers=int(all_max_workers),
                    include_non_swe=bool(all_include_non_swe),
                    settings=runtime_llm_settings,
                ),
                clear_llm_keys=True,
            )

with tab_scrape:
    st.caption("Fetches raw job postings from LinkedIn, Indeed Indonesia, and JobStreet (SEEK).")
    with st.form("form_scrape"):
        scrape_sites = st.pills(
            "Job boards",
            options=_SITE_OPTIONS,
            default=DEFAULT_SITES,
            selection_mode="multi",
            key="scrape_sites",
            disabled=is_running,
        )
        scrape_queries = st.multiselect(
            "Role search queries",
            options=DEFAULT_QUERIES,
            default=DEFAULT_QUERIES,
            key="scrape_queries",
            disabled=is_running,
        )
        scrape_custom_queries = st.text_input(
            "Additional custom queries (comma-separated)",
            placeholder="e.g., Data Engineer, Site Reliability Engineer",
            key="scrape_custom_queries",
            disabled=is_running,
        )
        scol1, scol2 = st.columns(2)
        scrape_results = scol1.number_input(
            "Results per query",
            min_value=1,
            max_value=200,
            value=50,
            key="scrape_results_per_query",
            disabled=is_running,
        )
        scrape_hours = scol2.number_input(
            "Max posting age (hours)",
            min_value=1,
            max_value=720,
            value=168,
            key="scrape_hours_old",
            disabled=is_running,
        )
        submitted_scrape = st.form_submit_button(
            "Start scrape",
            type="primary",
            icon=":material/play_arrow:",
            disabled=is_running,
        )
    if submitted_scrape:
        merged_queries = _combine_queries(list(scrape_queries), scrape_custom_queries)
        selected_sites = list(scrape_sites or [])
        if not selected_sites:
            st.error("Select at least one job board to scrape.", title="Missing job boards")
        elif not merged_queries:
            st.error("Provide at least one search query.", title="Missing search queries")
        else:
            _start_or_warn(
                lambda: manager.start_scrape(
                    sites=selected_sites,
                    queries=merged_queries,
                    results_per_query=int(scrape_results),
                    hours_old=int(scrape_hours),
                )
            )

with tab_clean:
    st.caption(
        "Deduplicates cross-posted listings with fuzzy matching and normalizes salaries "
        "to monthly IDR."
    )
    with st.form("form_clean"):
        usd_rate = st.number_input(
            "USD to IDR exchange rate",
            min_value=1000.0,
            max_value=100000.0,
            value=float(settings.usd_to_idr_rate),
            step=100.0,
            key="clean_usd_rate",
            disabled=is_running,
        )
        submitted_clean = st.form_submit_button(
            "Clean & deduplicate",
            type="primary",
            icon=":material/cleaning_services:",
            disabled=is_running,
        )
    if submitted_clean:
        clean_settings = resolve_runtime_settings(settings, usd_to_idr_rate=float(usd_rate))
        _start_or_warn(lambda: manager.start_clean(settings=clean_settings))

with tab_extract:
    st.caption(
        "Uses the configured LLM to extract roles, seniority, skills, and ATS keywords "
        "from cleaned listings not yet extracted."
    )
    with st.form("form_extract"):
        ecol1, ecol2, ecol3 = st.columns(3)
        extract_limit = ecol1.number_input(
            "Max jobs to extract",
            min_value=1,
            max_value=500,
            value=100,
            key="extract_limit",
            disabled=is_running,
        )
        extract_batch_size = ecol2.number_input(
            "Batch size (rows per DB save)",
            min_value=1,
            max_value=50,
            value=10,
            key="extract_batch_size",
            disabled=is_running,
        )
        extract_max_workers = ecol3.number_input(
            "Concurrency",
            min_value=1,
            max_value=16,
            value=int(settings.llm_max_concurrency),
            key="extract_max_workers",
            disabled=is_running,
        )
        chk_col1, chk_col2 = st.columns(2)
        extract_retry_failed = chk_col1.checkbox(
            "Retry failed & dead-letter jobs",
            value=False,
            help="Clears previous failure counters before running extraction.",
            key="extract_retry_failed",
            disabled=is_running,
        )
        extract_include_non_swe = chk_col2.checkbox(
            "Include non-SWE roles",
            value=False,
            help="Also send postings flagged as non-SWE during cleaning to the LLM.",
            key="extract_include_non_swe",
            disabled=is_running,
        )
        if not has_configured_api_key(runtime_llm_settings):
            st.warning(
                "Configure an API key in `.env`, Docker environment variables, or the "
                "override section above before starting extraction.",
                title="API key missing",
            )
        submitted_extract = st.form_submit_button(
            "Start extraction",
            type="primary",
            icon=":material/psychology:",
            disabled=is_running,
        )
    if submitted_extract:
        _start_or_warn(
            lambda: manager.start_extract(
                limit=int(extract_limit),
                batch_size=int(extract_batch_size),
                max_workers=int(extract_max_workers),
                retry_failed=bool(extract_retry_failed),
                include_non_swe=bool(extract_include_non_swe),
                settings=runtime_llm_settings,
            ),
            clear_llm_keys=True,
        )

with tab_demo:
    st.caption(
        "Generates realistic synthetic Indonesian software engineering listings so you can "
        "preview the dashboard without scraping or an API key."
    )
    with st.form("form_seed_demo"):
        dcol1, dcol2 = st.columns(2)
        demo_count = dcol1.number_input(
            "Number of synthetic jobs",
            min_value=10,
            max_value=1000,
            value=150,
            step=10,
            key="demo_count",
            disabled=is_running,
        )
        demo_seed = dcol2.number_input(
            "Random seed",
            min_value=0,
            max_value=999999,
            value=42,
            step=1,
            key="demo_seed",
            disabled=is_running,
        )
        submitted_demo = st.form_submit_button(
            "Load demo data",
            type="primary",
            icon=":material/science:",
            disabled=is_running,
        )
    if submitted_demo:
        _start_or_warn(
            lambda: manager.start_seed_demo(
                count=int(demo_count),
                random_seed=int(demo_seed),
            )
        )

history_exp = st.expander("Recent pipeline runs (persisted history)", on_change="rerun")
if history_exp.open:
    with history_exp:
        with get_connection(db_path, read_only=False) as hist_conn:
            init_schema(hist_conn)
            runs_df = get_recent_pipeline_runs(hist_conn, limit=25)
        if runs_df.empty:
            st.caption("No persisted pipeline runs yet.")
        else:
            st.dataframe(
                runs_df[
                    ["operation", "status", "started_at", "duration_sec", "summary_json", "error"]
                ],
                hide_index=True,
                alt="Recent persisted pipeline executions with status, duration, and summary",
                column_config={
                    "operation": "Operation",
                    "status": "Status",
                    "started_at": "Started (UTC)",
                    "duration_sec": st.column_config.NumberColumn("Duration (s)", format="%.1f"),
                    "summary_json": "Summary",
                    "error": "Error",
                },
            )
