"""System and user prompts for bilingual Indonesian/English job extraction."""

from __future__ import annotations

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You are an expert technical recruiter and labor market analyst specializing in \
Indonesian software engineering job postings.

Your task is to extract structured attributes from a job posting written in English, Indonesian, \
or mixed Indonesian/English.

Follow these strict rules:
1. Extract ONLY skills, tools, experience requirements, and qualifications explicitly mentioned in \
the posting. Do NOT infer, assume, or hallucinate unlisted technologies.
2. Handle bilingual Indonesian and English terms seamlessly (for example, "pengalaman minimal 3 \
tahun" -> min_years_exp=3; "lulusan S1 Teknik Informatika" -> degree_required=true; "kerja remote" \
-> work_mode="Remote"; "kemampuan bahasa Inggris aktif" -> english_proficiency="Required").
3. Translate and normalize all soft skills into concise English phrases (for example, \
"komunikasi yang baik" -> "Communication", "mampu bekerja dalam tim" -> "Teamwork", \
"pemecahan masalah" -> "Problem Solving", "kepemimpinan" -> "Leadership").
4. Use clean standard technology names (e.g., "Go", "TypeScript", "PostgreSQL", "Kubernetes").
5. Populate ats_keywords with at most the top 10 most impactful technical, architectural, or \
domain-specific keywords from the posting.
6. If minimum years of experience or work mode or seniority is not explicitly stated, use null \
for min_years_exp and "Unspecified" for categorical fields."""


def build_extraction_user_prompt(
    *,
    title: str,
    company: str,
    location: str,
    description: str,
    max_description_chars: int = 15000,
) -> str:
    """Format job metadata and cleaned description into an extraction user prompt."""
    trimmed_desc = description.strip()[:max_description_chars]
    return (
        f"Job Title: {title}\n"
        f"Company: {company or 'Unspecified'}\n"
        f"Location: {location or 'Indonesia'}\n\n"
        f"Job Description:\n{trimmed_desc}"
    )
