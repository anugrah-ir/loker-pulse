"""Tests for local Indonesian portal adapters (Glints, Kalibrr, Dealls)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner


def test_parse_glints_kalibrr_and_dealls_payloads() -> None:
    """Each local portal parser should normalize JSON listings into raw_jobs records."""
    from loker_pulse.ingestion.local_portals import parse_portal_payload

    glints = [
        {
            "id": "gl-1",
            "title": "Backend Engineer (Go)",
            "company": {"name": "PT Nusantara Tech"},
            "location": {"name": "Jakarta Selatan"},
            "salaries": [
                {"minAmount": 15000000, "maxAmount": 25000000, "currencyCode": "IDR"}
            ],
            "url": "https://glints.com/id/opportunities/jobs/gl-1",
            "createdAt": "2026-12-20T08:00:00Z",
            "description": "Build Go microservices.",
        }
    ]
    gl_recs = parse_portal_payload("glints", glints)
    assert len(gl_recs) == 1
    assert gl_recs[0]["source"] == "glints"
    assert gl_recs[0]["company"] == "PT Nusantara Tech"
    assert gl_recs[0]["location"] == "Jakarta Selatan"
    assert gl_recs[0]["min_amount"] == 15_000_000.0
    assert gl_recs[0]["max_amount"] == 25_000_000.0
    assert gl_recs[0]["currency"] == "IDR"
    assert gl_recs[0]["posted_at"] == date(2026, 12, 20)

    kalibrr = [
        {
            "id": 987,
            "name": "Full Stack Engineer",
            "company_name": "PT Karya Digital",
            "google_location": {"address_components": {"city": "Bandung"}},
            "base_salary": 12000000,
            "maximum_salary": 18000000,
            "salary_currency": "IDR",
            "salary_interval": "monthly",
            "url": "javascript:alert(1)",
            "activation_date": "2026-12-21T00:00:00Z",
            "description": "React and Node.js",
        }
    ]
    kb_recs = parse_portal_payload("kalibrr", kalibrr)
    assert len(kb_recs) == 1
    assert kb_recs[0]["source"] == "kalibrr"
    assert kb_recs[0]["source_job_id"] == "987"
    assert kb_recs[0]["location"] == "Bandung"
    assert kb_recs[0]["url"] is None  # sanitized!

    dealls = [
        {
            "id": "dl-5",
            "role": "Frontend Developer",
            "company": {"name": "PT Studio ID"},
            "city": "Yogyakarta",
            "salaryRange": {"min": 10000000, "max": 14000000, "currency": "IDR"},
            "slug": "frontend-developer-dl-5",
            "publishedAt": "2026-12-22",
            "description": "TypeScript and Next.js",
        }
    ]
    dl_recs = parse_portal_payload("dealls", dealls)
    assert len(dl_recs) == 1
    assert dl_recs[0]["source"] == "dealls"
    assert dl_recs[0]["url"] == "https://dealls.com/loker/frontend-developer-dl-5"
    assert dl_recs[0]["posted_at"] == date(2026, 12, 22)

    with pytest.raises(ValueError, match="Unsupported portal"):
        parse_portal_payload("unknown_portal", [])


def test_import_portal_cli_loads_json_into_duckdb(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """loker-pulse import-portal should ingest exported JSON snapshots idempotently."""
    from loker_pulse.cli import app
    from loker_pulse.db import get_connection

    db_file = tmp_path / "portal.duckdb"
    payload_file = tmp_path / "glints_export.json"
    payload_file.write_text(
        json.dumps(
            [
                {
                    "id": "gl-99",
                    "title": "DevOps Engineer",
                    "company": {"name": "PT Awan ID"},
                    "location": {"name": "Jakarta"},
                    "url": "https://glints.com/id/opportunities/jobs/gl-99",
                    "createdAt": "2026-12-23",
                    "description": "Kubernetes and Terraform.",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DB_PATH", str(db_file))
    runner = CliRunner()
    res = runner.invoke(app, ["import-portal", "--portal", "glints", "--file", str(payload_file)])
    assert res.exit_code == 0, res.output
    assert "inserted=1" in res.output

    with get_connection(db_file, read_only=True) as conn:
        count = conn.execute("SELECT COUNT(*) FROM raw_jobs WHERE source = 'glints'").fetchone()[0]
    assert count == 1
