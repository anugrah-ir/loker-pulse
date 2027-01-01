"""Pre-LLM relevance filtering for Indonesian software engineering job titles."""

from __future__ import annotations

import re

# Hard disqualifiers that indicate non-software engineering or corporate roles
# even when words like "engineer" or "software" (e.g., CAD software) appear.
_HARD_NON_SWE_RE = re.compile(
    r"\b(?:"
    r"mechanical|piping|electrical|elecr?ical|civil|chemical|industrial|"
    r"drilling|structural|hydraulic|hvac|precast|trackwork|commissioning|"
    r"material\s+handling|process\s+engineer|value\s+stream|manufacturing|"
    r"furniture|joinery|bim\b|drafter|siemens\s+nx|autocad|solidworks|"
    r"oil\s+and\s+gas|petroleum|mining|geolog\w*|power\s+plant|automotive|"
    r"energy\s+marshal|ak3|ah-64e|aircraft|pilot|surgical|biomedical|ppic|"
    r"procurement|purchasing|logistic\w*|accounting|tax\b|payroll|"
    r"hris|recruiter|talent\s+acquisition|receptionist|warehouse"
    r")\b",
    re.IGNORECASE,
)

# Strong software/cloud/data/QA signals that override soft non-SWE exclusions
# (e.g., "Freelance instruktur AI / Developer", "L2 Kubernetes Administrator").
_STRONG_SWE_RE = re.compile(
    r"\b(?:"
    r"software|developer|programmer|coder|coding|"
    r"back[\s-]?end|front[\s-]?end|full[\s-]?stack|"
    r"web\s+dev\w*|mobile\s+dev\w*|android|ios|flutter|kotlin|swift|"
    r"devops|devsecops|netdevops|sre|site\s+reliability|observability|infraops|"
    r"kubernetes|cloud\s+engineer|cloud\s+infrastructure|"
    r"golang|python|java|javascript|typescript|react|node\.?js|laravel|"
    r"dotnet|\.net|unity|salesforce|moodle|django|fastapi|spring\s+boot|"
    r"qa\s+(?:automation|engineer)|sdet|quality\s+assurance|testing\s+engineer|"
    r"ai\s+engineer|ml\s+engineer|machine\s+learning|data\s+engineer|"
    r"secure\s+development"
    r")\b",
    re.IGNORECASE,
)

# Soft exclusions rejected unless a strong SWE signal is also present.
_SOFT_NON_SWE_RE = re.compile(
    r"\b(?:"
    r"sales|marketing|b2b\s+tech\s+sales|"
    r"customer\s+service|helpdesk|it\s+support|technical\s+support|application\s+support|"
    r"project\s+manager|project\s+planner|scrum\s+master|delivery\s+manager|"
    r"portfolio\s+delivery|product\s+manager|business\s+analyst|erp\s+business|"
    r"field\s+engineer|project\s+engineer|leader\s+engineering|application\s+engineer|"
    r"product\s+steward|architectural\s+design|it\s+supervisor|"
    r"teacher|instructor|lecturer|trainer"
    r")\b",
    re.IGNORECASE,
)


def is_swe_relevant(title: str | None) -> bool:
    """Return True if a job title looks relevant to software engineering roles."""
    if not title:
        return False
    cleaned = title.strip()
    if not cleaned:
        return False

    if _HARD_NON_SWE_RE.search(cleaned):
        return False

    if _SOFT_NON_SWE_RE.search(cleaned):
        return bool(_STRONG_SWE_RE.search(cleaned))

    return True
