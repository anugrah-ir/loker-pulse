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
├── data/                    # Local DuckDB database & exports (gitignored)
├── src/
│   └── loker_pulse/
│       ├── cli.py           # Typer CLI entrypoint
│       ├── config.py        # Environment & pipeline configuration
│       ├── db.py            # DuckDB schema & repository helpers
│       ├── ingestion/       # JobSpy scraper & query matrix
│       ├── processing/      # Deduplication, salary parser, skill canonicalizer
│       ├── extraction/      # Pydantic schemas, prompts, LLM batch extractor
│       └── analytics/       # DuckDB analytical queries for dashboard
├── app/
│   └── dashboard.py         # Streamlit interactive dashboard
├── tests/                   # Pytest unit tests
├── .env.example             # Environment variable template
├── pyproject.toml           # Project metadata & dependencies
└── README.md
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/loker-pulse.git
cd loker-pulse

# Using uv (recommended)
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

### 2. Configure Environment

Copy `.env.example` to `.env` and add your LLM API key:

```bash
cp .env.example .env
```

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
DB_PATH=data/loker_pulse.duckdb
```

### 3. Run the Pipeline

```bash
# Initialize DuckDB tables
loker-pulse init-db

# Step 1: Scrape jobs from LinkedIn, Indeed, and JobStreet Indonesia
loker-pulse scrape --results-per-query 50 --hours-old 168

# Step 2: Deduplicate listings and normalize salaries
loker-pulse clean

# Step 3: Extract structured attributes using LLM & canonicalize skills
loker-pulse extract --batch-size 20

# Or run the full pipeline end-to-end
loker-pulse run-all
```

### 4. Launch the Dashboard

```bash
streamlit run app/dashboard.py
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