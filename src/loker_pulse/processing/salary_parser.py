"""Normalizes Indonesian and USD salary strings and structured fields to monthly IDR."""

from __future__ import annotations

import math
import re
from typing import Final

MIN_MONTHLY_IDR: Final[int] = 2_000_000
MAX_MONTHLY_IDR: Final[int] = 300_000_000

_INTERVAL_MULTIPLIERS: Final[dict[str, float]] = {
    "yearly": 1.0 / 12.0,
    "year": 1.0 / 12.0,
    "annual": 1.0 / 12.0,
    "annually": 1.0 / 12.0,
    "annum": 1.0 / 12.0,
    "yr": 1.0 / 12.0,
    "yrs": 1.0 / 12.0,
    "tahun": 1.0 / 12.0,
    "thn": 1.0 / 12.0,
    "pa": 1.0 / 12.0,
    "monthly": 1.0,
    "month": 1.0,
    "mo": 1.0,
    "bulan": 1.0,
    "bln": 1.0,
    "weekly": 52.0 / 12.0,
    "week": 52.0 / 12.0,
    "wk": 52.0 / 12.0,
    "minggu": 52.0 / 12.0,
    "daily": 22.0,
    "day": 22.0,
    "hari": 22.0,
    "hourly": 160.0,
    "hour": 160.0,
    "hr": 160.0,
    "jam": 160.0,
}

_UNIT_MULTIPLIERS: Final[dict[str, float]] = {
    "jt": 1_000_000.0,
    "juta": 1_000_000.0,
    "m": 1_000_000.0,
    "rb": 1_000.0,
    "ribu": 1_000.0,
    "k": 1_000.0,
}

_RANGE_SEP = r"(?:-|–|—|to|s/?d|hingga|sampai)"
_NUM = r"(\d+(?:[.,]\d+)*)"
_IDR_UNIT = r"(jt|juta|m|rb|ribu|k)?"
_USD_UNIT = r"(k)?"

_IDR_CURRENCY_PATTERN = re.compile(
    rf"(?:rp\.?|idr)\s*{_NUM}\s*{_IDR_UNIT}\b"
    rf"(?:\s*{_RANGE_SEP}\s*(?:rp\.?|idr)?\s*{_NUM}\s*{_IDR_UNIT}\b)?",
    re.IGNORECASE,
)

_JUTA_RANGE_PATTERN = re.compile(
    rf"\b{_NUM}\s*(jt|juta)?\s*{_RANGE_SEP}\s*{_NUM}\s*(jt|juta)\b",
    re.IGNORECASE,
)

_JUTA_SINGLE_PATTERN = re.compile(
    rf"\b{_NUM}\s*(jt|juta)\b",
    re.IGNORECASE,
)

_USD_PATTERN = re.compile(
    rf"(?:\$|us\$|usd)\s*{_NUM}\s*{_USD_UNIT}\b"
    rf"(?:\s*{_RANGE_SEP}\s*(?:\$|us\$|usd)?\s*{_NUM}\s*{_USD_UNIT}\b)?",
    re.IGNORECASE,
)

_INTERVAL_HINT_PATTERN = re.compile(
    r"^\s*(?:/\s*|per\s+)?(yearly|year|annual(?:ly)?|annum|yrs?|tahun|thn|p\.?a\.?|"
    r"monthly|month|mo|bulan|bln|weekly|week|wk|minggu|daily|day|hari|hourly|hour|hr|jam)\b",
    re.IGNORECASE,
)

_SALARY_CONTEXT_RE = re.compile(
    r"\b(?:salary|salaries|gaji|compensation|remuneration|penghasilan|take[\s-]?home|thp|"
    r"base\s+pay|monthly\s+pay|up\s+to)\b",
    re.IGNORECASE,
)

_NON_SALARY_CONTEXT_RE = re.compile(
    r"\b(?:meal|transport|makan|bensin|bonus|allowance|tunjangan|pulsa|parkir|thr|"
    r"insurance|bpjs|relocation|sign[\s-]?on|signing|referral|commission|komisi|"
    r"stipend|housing|akomodasi|deposit|penalty|denda|tuition|scholarship)\b",
    re.IGNORECASE,
)


def _is_valid_number(value: float | int | None) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _parse_numeric_token(raw_num: str) -> float | None:
    token = raw_num.strip()
    if not token:
        return None
    # Grouped thousands such as "10.000.000" or "2,000" or "12,000,000"
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", token):
        return float(token.replace(".", "").replace(",", ""))
    # Decimal values such as "12.5" or "14,5"
    if re.fullmatch(r"\d+[.,]\d{1,2}", token):
        return float(token.replace(",", "."))
    if re.fullmatch(r"\d+", token):
        return float(token)
    # Mixed separators like "10,000.50" or "10.000,50"
    last_dot = token.rfind(".")
    last_comma = token.rfind(",")
    if last_dot > last_comma and len(token) - last_dot - 1 <= 2:
        return float(token.replace(",", ""))
    if last_comma > last_dot and len(token) - last_comma - 1 <= 2:
        return float(token.replace(".", "").replace(",", "."))
    return float(token.replace(".", "").replace(",", ""))


def _resolve_interval_multiplier(interval: str | None) -> float:
    if not interval:
        return 1.0
    normalized = interval.strip().lower().replace(".", "")
    return _INTERVAL_MULTIPLIERS.get(normalized, 1.0)


def _apply_bounds(min_idr: float | None, max_idr: float | None) -> tuple[int | None, int | None]:
    if min_idr is None and max_idr is None:
        return (None, None)
    if min_idr is None:
        min_idr = max_idr
    if max_idr is None:
        max_idr = min_idr
    assert min_idr is not None and max_idr is not None

    min_int = int(round(min_idr))
    max_int = int(round(max_idr))
    if min_int > max_int:
        return (None, None)
    if min_int < MIN_MONTHLY_IDR or max_int > MAX_MONTHLY_IDR:
        return (None, None)
    return (min_int, max_int)


def _extract_interval_after_match(text: str, end_pos: int) -> float:
    snippet = text[end_pos : end_pos + 30]
    hint = _INTERVAL_HINT_PATTERN.match(snippet)
    if hint:
        return _resolve_interval_multiplier(hint.group(1))
    return 1.0


def _compute_from_match(
    num1_str: str,
    unit1_str: str | None,
    num2_str: str | None,
    unit2_str: str | None,
    currency_multiplier: float,
    interval_multiplier: float,
) -> tuple[int | None, int | None]:
    val1 = _parse_numeric_token(num1_str)
    if val1 is None:
        return (None, None)

    eff_unit2 = unit2_str.lower() if unit2_str else None
    eff_unit1 = unit1_str.lower() if unit1_str else eff_unit2

    mult1 = _UNIT_MULTIPLIERS.get(eff_unit1, 1.0) if eff_unit1 else 1.0
    min_idr = val1 * mult1 * currency_multiplier * interval_multiplier

    if num2_str is not None:
        val2 = _parse_numeric_token(num2_str)
        if val2 is None:
            return (None, None)
        mult2 = _UNIT_MULTIPLIERS.get(eff_unit2, 1.0) if eff_unit2 else 1.0
        max_idr = val2 * mult2 * currency_multiplier * interval_multiplier
    else:
        max_idr = min_idr

    return _apply_bounds(min_idr, max_idr)


def _score_description_context(text: str, start: int, end: int) -> int:
    """Return 2 for salary context, 1 for neutral, or 0 for allowance/bonus noise."""
    before = text[max(0, start - 35) : start]
    after = text[end : min(len(text), end + 30)]
    local_window = f"{before} {after}"
    has_salary = bool(_SALARY_CONTEXT_RE.search(before))
    has_noise = bool(_NON_SALARY_CONTEXT_RE.search(local_window))
    if has_noise and not has_salary:
        return 0
    if has_salary or _SALARY_CONTEXT_RE.search(after):
        return 2
    return 1


def _parse_text_salary(
    text: str,
    usd_to_idr: float,
    *,
    prefer_salary_context: bool = False,
) -> tuple[int | None, int | None]:
    pattern_specs: tuple[tuple[re.Pattern[str], float, bool], ...] = (
        (_IDR_CURRENCY_PATTERN, 1.0, False),
        (_JUTA_RANGE_PATTERN, 1.0, False),
        (_JUTA_SINGLE_PATTERN, 1.0, True),
        (_USD_PATTERN, usd_to_idr, False),
    )
    best_score = 0
    best_result: tuple[int | None, int | None] = (None, None)

    for pattern, currency_mult, is_single in pattern_specs:
        for match in pattern.finditer(text):
            interval_mult = _extract_interval_after_match(text, match.end())
            num2 = None if is_single else match.group(3)
            unit2 = None if is_single else match.group(4)
            result = _compute_from_match(
                match.group(1),
                match.group(2),
                num2,
                unit2,
                currency_multiplier=currency_mult,
                interval_multiplier=interval_mult,
            )
            if result == (None, None):
                continue
            if not prefer_salary_context:
                return result
            score = _score_description_context(text, match.start(), match.end())
            if score == 0:
                continue
            if score > best_score:
                best_score = score
                best_result = result
                if score == 2:
                    return best_result

    return best_result


def parse_salary_to_idr_monthly(
    salary_raw: str | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    currency: str | None = None,
    interval: str | None = None,
    usd_to_idr: float = 16200.0,
    description_raw: str | None = None,
) -> tuple[int | None, int | None]:
    """Normalize structured JobSpy salary fields or raw salary text to monthly IDR bounds."""
    has_min = _is_valid_number(min_amount)
    has_max = _is_valid_number(max_amount)

    if has_min or has_max:
        curr = currency.strip().upper() if isinstance(currency, str) and currency.strip() else None
        if curr in (None, "IDR", "RP"):
            curr_mult = 1.0
        elif curr in ("USD", "$", "US$"):
            curr_mult = usd_to_idr
        else:
            curr_mult = 0.0

        if curr_mult > 0.0:
            interval_mult = _resolve_interval_multiplier(interval)
            min_val = float(min_amount) if has_min else None
            max_val = float(max_amount) if has_max else None
            # Handle SEEK/JobStreet shorthand where monthly IDR is entered in millions (e.g. 10-13)
            if curr == "IDR" and interval_mult == 1.0:
                provided = [v for v in (min_val, max_val) if v is not None]
                if provided and all(1.0 <= v <= 300.0 for v in provided):
                    min_val = min_val * 1_000_000.0 if min_val is not None else None
                    max_val = max_val * 1_000_000.0 if max_val is not None else None
            min_idr = min_val * curr_mult * interval_mult if min_val is not None else None
            max_idr = max_val * curr_mult * interval_mult if max_val is not None else None
            structured_result = _apply_bounds(min_idr, max_idr)
            if structured_result != (None, None):
                return structured_result

    if isinstance(salary_raw, str) and salary_raw.strip():
        parsed_raw = _parse_text_salary(salary_raw, usd_to_idr)
        if parsed_raw != (None, None):
            return parsed_raw

    if isinstance(description_raw, str) and description_raw.strip():
        return _parse_text_salary(description_raw, usd_to_idr, prefer_salary_context=True)

    return (None, None)
