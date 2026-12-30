# LokerPulse

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white) ![DuckDB](https://img.shields.io/badge/DuckDB-Analytics-FFF000?logo=duckdb&logoColor=black) ![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green)

**LokerPulse** is an end-to-end job market intelligence pipeline for Indonesian software engineering roles. It aggregates job postings across major job boards, cleans and deduplicates listings, extracts structured technical and soft-skill requirements using LLMs, and visualizes actionable career insights in an interactive dashboard.

Built to answer data-driven career questions:

* *Which programming languages, frameworks, and cloud tools are actually in highest demand in Indonesia?*
* *What tech stack combinations appear together most frequently (e.g., Go + PostgreSQL + Kubernetes vs. TypeScript + React + Node.js)?*
* *What are the realistic salary ranges (P25, Median, P75) by role, seniority, and work mode?*
* *Which ATS keywords and soft skills should be prioritized on a resume?*

---

## Architecture Overview

```text
+-------------------+     +-----------------------+     +---------------------------+
|   Job Portals     |     |   Ingestion Layer     |     |   Storage (DuckDB)        |
| LinkedIn, Indeed, | --> | python-jobspy +       | --> | raw_jobs (append-only)    |
| JobStreet (SEEK)  |     | Query Matrix + Jitter |     +-------------+-------------+
+-------------------+     +-----------------------+                   |
                                                                      v
+-------------------+     +-----------------------+     +---------------------------+
| Streamlit App     |     |  Enrichment Layer     |     | Cleaning & Normalization  |
| Interactive       | <-- | LLM Structured Output | <-- | Fuzzy Deduplication       |
| Market Dashboard  |     | + Skill Canonicalizer |     | + IDR Salary Parser       |
+-------------------+     +-----------------------+     +---------------------------+
```

---

## Key Features (MVP)

* **Multi-Portal Job Ingestion:** Automated scraping across LinkedIn, Indeed Indonesia, and JobStreet (SEEK) using a configurable software engineering query matrix (Full Stack, Backend, Frontend, Mobile, DevOps).
* **Fuzzy Deduplication:** Eliminates cross-posted duplicates using normalized company/title keys and `rapidfuzz` similarity matching.
* **Indonesian Salary Normalizer:** Parses diverse salary formats (`Rp 10.000.000 - Rp 15.000.000`, `12-18 jt`, USD monthly/annual) into standardized monthly IDR figures (`salary_min_idr_mo`, `salary_max_idr_mo`).
* **LLM Structured Extraction:** Converts unstructured bilingual (Indonesian/English) job descriptions into validated Pydantic schemas extracting role category, seniority, years of experience, hard skills, architecture concepts, AI dev tools, soft skills, and ATS keywords.
* **Skill Canonicalization:** Maps skill aliases (`ReactJS`, `React.js` -> `React`; `Golang` -> `Go`; `Postgres` -> `PostgreSQL`) for accurate frequency analysis.
* **Interactive Analytics Dashboard:** Streamlit + Plotly dashboard featuring skill demand rankings, tech stack co-occurrence heatmaps, salary percentile distributions, and an ATS keyword explorer.
* **Browser-Based Pipeline Control:** Run scraping, cleaning, LLM extraction, full pipeline runs, or demo data seeding directly from the **Data pipeline** page with live progress, run logs, cancellation, and optional in-memory LLM overrides — no CLI required.
* **Docker-Ready Deployment:** Runs as a self-contained web app via Docker Compose with persistent DuckDB storage under `./data`.

---

## Tech Stack

* **Language:** Python 3.11+
* **Data Ingestion:** `python-jobspy`
* **Database & Analytics:** `DuckDB`, `Pandas`
* **Data Validation & Config:** `Pydantic v2`, `pydantic-settings`
* **Deduplication:** `rapidfuzz`
* **LLM Extraction:** `google-genai` (Gemini Flash) / OpenAI-compatible structured outputs
* **CLI & Logging:** `Typer`, `Loguru`
* **Visualization:** `Streamlit`, `Plotly`

---

## Project Structure

```text
loker-pulse/
├── .streamlit/
│   └── config.toml          # Container-ready Streamlit server configuration
├── data/                    # Persistent DuckDB database & exports (gitignored)
├── src/
│   └── loker_pulse/
│       ├── cli.py           # Optional Typer CLI entrypoint
│       ├── config.py        # Environment & pipeline configuration
│       ├── db.py            # DuckDB schema, stats, & repository helpers
│       ├── pipeline.py      # Thread-safe background pipeline runner for the web UI
│       ├── ingestion/       # JobSpy scraper & query matrix
│       ├── processing/      # Deduplication, salary parser, skill canonicalizer
│       ├── extraction/      # Pydantic schemas, prompts, LLM batch extractor
│       └── analytics/       # DuckDB analytical queries for dashboard
├── app/
│   ├── dashboard.py         # Multipage Streamlit entrypoint (auto-initializes DB)
│   └── app_pages/
│       ├── overview.py      # Market overview dashboard & empty-state quick start
│       └── pipeline.py      # Browser-based data pipeline control center
├── tests/                   # Pytest unit & AppTest tests
├── .dockerignore
├── .env.example             # Environment variable template
├── compose.yaml             # Docker Compose service definition
├── Dockerfile               # Production container image
├── pyproject.toml           # Project metadata & dependencies
└── README.md
```

---

## Quickstart (Docker — Recommended)

No Python setup or CLI commands are required.

### 1. (Optional) Configure `.env`

Copy `.env.example` to `.env` if you want default LLM credentials preloaded into the container (you can also enter an in-memory API key directly in the web UI):

```bash
cp .env.example .env
```

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
DB_PATH=data/loker_pulse.duckdb
```

### 2. Start the Web App

```bash
docker compose up --build
```

Open **http://localhost:8501** in your browser. The DuckDB database is initialized automatically and persisted in `./data/loker_pulse.duckdb`.

* **Market overview:** Explore KPIs, skill rankings, stack co-occurrence heatmaps, salary benchmarks, and ATS keywords. On an empty database, click **Load demo data (150 jobs)** right in the browser to preview immediately.
* **Data pipeline:** Trigger **Full pipeline** (`scrape -> clean -> extract`), **Scrape jobs**, **Clean & deduplicate**, **LLM extraction**, or **Demo data** from the browser with live progress, run logs, and a **Stop run** button.

---

## Local Development (Optional)

### 1. Install

```bash
git clone https://github.com/<your-username>/loker-pulse.git
cd loker-pulse

# Using uv (recommended)
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

### 2. Launch the Web App Locally

```bash
streamlit run app/dashboard.py
```

### 3. Run Tests & Linter

```bash
pytest
ruff check .
```

### 4. Optional CLI Usage

If you prefer running the ETL pipeline from a terminal (e.g., for cron jobs or CI), the `loker-pulse` CLI is still available:

```bash
loker-pulse init-db
loker-pulse seed-demo --count 150
loker-pulse scrape --results-per-query 50 --hours-old 168
loker-pulse clean
loker-pulse extract --batch-size 20
loker-pulse run-all
```

---

## Roadmap

* \[x\] **MVP:** Multi-portal scraping (LinkedIn, Indeed, JobStreet), DuckDB storage, deduplication, salary normalization, LLM structured extraction, and Streamlit dashboard.
* \[ \] **Phase 2:** Add API-intercept scrapers for local Indonesian tech portals (Glints, Dealls, Kalibrr).
* \[ \] **Phase 3:** Resume Gap Analyzer (upload your resume PDF/Markdown to compare your skills against live market demand).
* \[ \] **Phase 4:** Scheduled weekly snapshots via GitHub Actions to track market trends over time.

---

## Disclaimer

This project is built for personal research, career planning, and educational portfolio purposes. Please respect the rate limits and Terms of Service of all third-party job boards, avoid aggressive scraping, and do not redistribute proprietary job listing datasets commercially.

## License

MIT License. See [LICENSE](LICENSE) for details.