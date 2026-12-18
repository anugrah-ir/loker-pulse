"""Pydantic v2 structured output schema for LLM job extraction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class JobExtraction(BaseModel):
    """Structured attributes extracted from an Indonesian/English SWE job posting."""

    role_category: Literal[
        "Full Stack",
        "Backend",
        "Frontend",
        "Mobile",
        "DevOps/Cloud",
        "AI/Data",
        "QA/Test",
        "Other",
    ]
    seniority: Literal[
        "Intern",
        "Junior",
        "Mid",
        "Senior",
        "Lead/Staff",
        "Unspecified",
    ]
    min_years_exp: int | None = Field(
        None,
        ge=0,
        le=20,
        description="Minimum years of experience required as an integer",
    )
    work_mode: Literal["Onsite", "Hybrid", "Remote", "Unspecified"]
    programming_languages: list[str] = Field(default_factory=list)
    frameworks_libraries: list[str] = Field(default_factory=list)
    databases: list[str] = Field(default_factory=list)
    cloud_devops_tools: list[str] = Field(default_factory=list)
    architecture_concepts: list[str] = Field(default_factory=list)
    ai_dev_tools: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    ats_keywords: list[str] = Field(default_factory=list)
    english_proficiency: Literal["Required", "Plus", "Not Mentioned"]
    degree_required: bool = False
