"""Tests for pre-LLM software engineering role relevance filtering."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    "title",
    [
        "Mechanical Design Engineer",
        "Senior Piping Engineer",
        "WEC Drilling Engineer",
        "AH-64E Instructor/Operator, Indonesia",
        "Electrical Drafter Manager",
        "SENIOR ELECRICAL ENGINEER - PROJECT",
        "BIM Manager – Furniture, Interior & Joinery | On-site in Kuta, Lombok",
        "Site Engineer - Precast",
        "Trackwork Design Engineer",
        "Energy Marshal (AK3 Listrik) (English Speaker)",
        "Procurement & Purchasing Admin (RFQ & Ordering)",
        "Procurement and Logistic Manager",
        "Accounting Staff - for GPAS Position",
        "B2B Tech Sales Specialist (Remote & International)",
        "IT SALES EXECUTIVE",
        "IT Support",
        "IT Application Support Level 2",
        "Technical Support Engineer",
        "Technical Support Engineer Intern",
        "HRIS Project Manager",
        "IT Project Manager",
        "Delivery Project Manager",
        "Scrum Master",
        "Project Planner (12-month Fixed Term Contract)",
        "Application Engineer (Mechanical)",
        "Product Design Engineer(Using Siemens NX Software)",
        "PPIC/FURNITURE PRODUCT ENGINEER",
        "IE Senior Process Engineer",
        "IE Value Stream Engineer",
        "Material Handling Engineer",
        "Associate Commissioning Engineer",
        "Associate Field Engineer",
        "Customer Service Engineer (Indonesia)",
        "Project Engineer",
        "Leader Engineering",
        "ERP Business Analyst – End-to-End Implementation",
        "Senior Engineer Integration (Oil and Gas)",
        "Product Steward - Surgical",
        "Architectural Design & Engineering Drafter",
        "(Part-Time) Programming Teacher Cimanggu",
        "Senior Technical Product Manager, Accommodation",
        "Vice President/Senior Vice President, Portfolio Delivery Manager – Technology",
        "mechanical engineering piping & Tank",
        "IT Supervisor",
        "",
        None,
    ],
)
def test_is_swe_relevant_rejects_non_swe_roles(title: str | None) -> None:
    """Non-software engineering, ops, sales, and support roles should be filtered out."""
    from loker_pulse.processing.relevance import is_swe_relevant

    assert is_swe_relevant(title) is False


@pytest.mark.parametrize(
    "title",
    [
        "Software Engineer",
        "Senior Backend Engineer - Golang (SDE 3)",
        "Back End Engineer (Credit) - Sea Labs",
        "Frontend Developer",
        "Senior Full Stack Engineer",
        "Fullstack Programmer",
        "Android Developer (Native, Kotlin)",
        "iOS Engineer – AI-first & Microscopy",
        "Mobile Developer (Flutter)",
        "DevOps Engineer",
        "Senior DevSecOps Engineer",
        "Site Reliability Engineer (SRE)",
        "L2 Kubernetes Administrator",
        "Cloud Infrastructure Lead",
        "AI Engineer",
        "SENIOR DATA ENGINEER",
        "Data Analyst",
        "QA Automation Engineer",
        "QA Engineer (Technical Support)",
        "Testing Engineer",
        "UI/UX Engineer (IT)",
        "Unity Developer",
        "Senior Unity Software Engineer",
        "Salesforce Developer",
        "Dotnet Developer",
        "Laravel Programmer Intern Batch Januari 2027 (PAID)",
        "Tech Lead (.NET)",
        "Product Engineer",
        "System Analyst (Malang)",
        "Web Developer",
        "Freelance instruktur AI / Developer",
        "Senior Secure Development & Hardening",
        "NetDevOps - Networking & Automation",
        "Observability Engineer",
        "IT Network & Security",
    ],
)
def test_is_swe_relevant_keeps_real_swe_roles(title: str) -> None:
    """Genuine software, cloud, data, mobile, QA, and security roles must be kept."""
    from loker_pulse.processing.relevance import is_swe_relevant

    assert is_swe_relevant(title) is True
