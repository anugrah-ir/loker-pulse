"""Tests for Indonesian and USD salary normalization."""

import math

import pytest


def test_structured_idr_monthly_salary() -> None:
    """Structured IDR monthly fields from JobSpy should pass through as integers."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    assert parse_salary_to_idr_monthly(
        salary_raw=None,
        min_amount=12_000_000.0,
        max_amount=18_000_000.0,
        currency="IDR",
        interval="monthly",
        usd_to_idr=16200.0,
    ) == (12_000_000, 18_000_000)


def test_structured_usd_yearly_and_hourly_conversions() -> None:
    """Structured USD yearly and hourly amounts should convert to monthly IDR."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    # $24,000 - $36,000 / year at 16,200 => $2,000 - $3,000 / month => 32.4M - 48.6M IDR
    assert parse_salary_to_idr_monthly(
        None,
        min_amount=24_000.0,
        max_amount=36_000.0,
        currency="USD",
        interval="yearly",
        usd_to_idr=16200.0,
    ) == (32_400_000, 48_600_000)

    # $15 - $25 / hour * 160 * 16,200 => 38,880,000 - 64,800,000
    assert parse_salary_to_idr_monthly(
        None,
        min_amount=15.0,
        max_amount=25.0,
        currency="USD",
        interval="hourly",
        usd_to_idr=16200.0,
    ) == (38_880_000, 64_800_000)


def test_structured_nan_amounts_fall_back_to_raw_string() -> None:
    """Pandas NaN numeric fields should fall back gracefully to salary_raw parsing."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    assert parse_salary_to_idr_monthly(
        salary_raw="Rp 10.000.000 - Rp 15.000.000",
        min_amount=math.nan,
        max_amount=math.nan,
        currency=None,
        interval=None,
        usd_to_idr=16200.0,
    ) == (10_000_000, 15_000_000)


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("Rp 10.000.000 - Rp 15.000.000", (10_000_000, 15_000_000)),
        ("IDR 12,000,000 - 18,000,000", (12_000_000, 18_000_000)),
        ("10 - 15 jt", (10_000_000, 15_000_000)),
        ("10-15 juta / bulan", (10_000_000, 15_000_000)),
        ("Rp 12.5 jt - Rp 17.5 juta", (12_500_000, 17_500_000)),
        ("Rp 14,5 juta", (14_500_000, 14_500_000)),
        ("$2,000 - $3,000 / month", (32_400_000, 48_600_000)),
        ("USD 3,000 - 4,000 monthly", (48_600_000, 64_800_000)),
        ("$36,000 - $48,000 / year", (48_600_000, 64_800_000)),
        ("Rp 180.000.000 - Rp 240.000.000 / year", (15_000_000, 20_000_000)),
    ],
)
def test_regex_salary_raw_formats(
    raw_text: str,
    expected: tuple[int | None, int | None],
) -> None:
    """Various Indonesian and USD salary strings should normalize to monthly IDR."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    assert (
        parse_salary_to_idr_monthly(
            salary_raw=raw_text,
            min_amount=None,
            max_amount=None,
            currency=None,
            interval=None,
            usd_to_idr=16200.0,
        )
        == expected
    )


def test_description_fallback_extracts_salary_and_ignores_noise() -> None:
    """Description fallback should parse explicit salaries and ignore unrelated numbers."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    desc_with_salary = (
        "Join our Jakarta engineering team with 3+ years experience. "
        "Compensation: Rp 18.000.000 - Rp 25.000.000 per month plus BPJS."
    )
    assert parse_salary_to_idr_monthly(
        salary_raw=None,
        min_amount=None,
        max_amount=None,
        currency=None,
        interval=None,
        usd_to_idr=16200.0,
        description_raw=desc_with_salary,
    ) == (18_000_000, 25_000_000)

    desc_without_salary = (
        "We serve 500+ enterprise clients in 2026 and need 5 years of Go experience."
    )
    assert parse_salary_to_idr_monthly(
        salary_raw=None,
        min_amount=None,
        max_amount=None,
        currency=None,
        interval=None,
        usd_to_idr=16200.0,
        description_raw=desc_without_salary,
    ) == (None, None)


def test_sanity_bounds_filter_outliers() -> None:
    """Salaries below 2M IDR or above 300M IDR per month should be discarded."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    # Too low (< 2M IDR/mo)
    assert parse_salary_to_idr_monthly("Rp 500.000 - Rp 1.000.000") == (None, None)
    # Too high (> 300M IDR/mo)
    assert parse_salary_to_idr_monthly("Rp 400.000.000 - Rp 500.000.000") == (None, None)
    # Boundary valid values
    assert parse_salary_to_idr_monthly("Rp 2.000.000 - Rp 300.000.000") == (
        2_000_000,
        300_000_000,
    )


def test_structured_shorthand_idr_millions_from_seek() -> None:
    """SEEK/JobStreet shorthand like IDR 10 - 13 (monthly) should normalize to millions."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    assert parse_salary_to_idr_monthly(
        salary_raw="IDR 10 - 13 (monthly)",
        min_amount=10.0,
        max_amount=13.0,
        currency="IDR",
        interval="monthly",
    ) == (10_000_000, 13_000_000)

    # Large non-shorthand numbers like 30000 - 50000 must NOT be scaled to billions
    assert parse_salary_to_idr_monthly(
        salary_raw="IDR 30000 - 50000 (monthly)",
        min_amount=30_000.0,
        max_amount=50_000.0,
        currency="IDR",
        interval="monthly",
    ) == (None, None)


def test_description_prefers_salary_context_over_allowance_amount() -> None:
    """Description fallback should prefer compensation lines over meal/bonus allowances."""
    from loker_pulse.processing.salary_parser import parse_salary_to_idr_monthly

    desc = (
        "Benefits include Rp 3.000.000 meal allowance and transport stipend. "
        "Monthly salary: Rp 18.000.000 - Rp 24.000.000 depending on experience."
    )
    assert parse_salary_to_idr_monthly(description_raw=desc) == (18_000_000, 24_000_000)

    desc_only_allowance = (
        "We offer a sign-on bonus of Rp 5.000.000 and relocation allowance of Rp 4.000.000."
    )
    assert parse_salary_to_idr_monthly(description_raw=desc_only_allowance) == (None, None)
