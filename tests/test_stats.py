"""Unit tests for pure compensation normalization and stats helpers in stats.py."""

from datetime import datetime, timedelta, timezone

import pytest

from scout.schemas import BatchResult, Posting, PostingSkills
from scout.stats import (
    annualise_amount,
    compute_comp_stats,
    compute_demand_stats,
    compute_outlook_signals,
    convert_currency,
    merge_skill_counts,
    normalize_skill,
    percentile,
    posting_midpoint_salary,
    trim_salary_outliers,
)


def _make_posting(
    pid: str,
    *,
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_period: str = "annual",
    salary_is_predicted: bool = False,
    currency: str = "USD",
) -> Posting:
    return Posting(
        id=pid,
        title="Data Analyst",
        company="Acme",
        location="Austin, TX",
        created=datetime(2026, 12, 1, tzinfo=timezone.utc),
        description="SQL and Python",
        salary_min=salary_min,
        salary_max=salary_max,
        salary_period=salary_period,
        salary_is_predicted=salary_is_predicted,
        currency=currency,
        url=f"https://example.com/{pid}",
    )


def test_annualise_amount():
    assert annualise_amount(50.0, "hourly") == pytest.approx(104000.0)
    assert annualise_amount(5000.0, "monthly") == pytest.approx(60000.0)
    assert annualise_amount(1000.0, "weekly") == pytest.approx(52000.0)
    assert annualise_amount(300.0, "daily") == pytest.approx(78000.0)
    assert annualise_amount(95000.0, "annual") == pytest.approx(95000.0)

    with pytest.raises(ValueError):
        annualise_amount(-10.0, "annual")


def test_posting_midpoint_salary():
    assert posting_midpoint_salary(_make_posting("1", salary_min=80000, salary_max=100000)) == 90000.0
    assert posting_midpoint_salary(_make_posting("2", salary_min=80000)) == 80000.0
    assert posting_midpoint_salary(_make_posting("3", salary_max=100000)) == 100000.0
    assert posting_midpoint_salary(_make_posting("4")) is None


def test_percentile_linear_interpolation():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(vals, 0.25) == pytest.approx(20.0)
    assert percentile(vals, 0.50) == pytest.approx(30.0)
    assert percentile(vals, 0.75) == pytest.approx(40.0)
    assert percentile([42.0], 0.50) == pytest.approx(42.0)


def test_compute_comp_stats_mixed_periods_excludes_predicted_and_none():
    postings = [
        # Disclosed annual midpoints:
        _make_posting("1", salary_min=70000, salary_max=90000, salary_period="annual"),  # 80,000
        _make_posting("2", salary_min=100000, salary_max=100000, salary_period="annual"),  # 100,000
        # Hourly -> 50 * 2080 = 104,000
        _make_posting("3", salary_min=50, salary_max=50, salary_period="hourly"),
        # Monthly -> 10,000 * 12 = 120,000
        _make_posting("4", salary_min=10000, salary_max=10000, salary_period="monthly"),
        # Annual single bound -> 140,000
        _make_posting("5", salary_min=140000, salary_period="annual"),
        # Predicted salary -> excluded from disclosed, counted in n_predicted_excluded
        _make_posting(
            "6",
            salary_min=90000,
            salary_max=110000,
            salary_period="annual",
            salary_is_predicted=True,
        ),
        # No salary disclosed -> neither disclosed nor predicted
        _make_posting("7"),
        _make_posting("8"),
    ]
    # Sorted disclosed annual: [80000, 100000, 104000, 120000, 140000]
    stats, flags = compute_comp_stats(postings)
    assert stats.currency == "USD"
    assert stats.period == "annual"
    assert stats.n_disclosed == 5
    assert stats.n_predicted_excluded == 1
    assert stats.disclosure_rate == pytest.approx(5 / 8, abs=1e-4)
    assert stats.p25 == pytest.approx(100000.0)
    assert stats.median == pytest.approx(104000.0)
    assert stats.p75 == pytest.approx(120000.0)
    assert any("predicted salary" in f for f in flags)


def test_compute_comp_stats_fewer_than_five_omits_percentiles():
    postings = [
        _make_posting("1", salary_min=80000, salary_max=90000),
        _make_posting("2", salary_min=90000, salary_max=100000),
        _make_posting("3"),
        _make_posting("4"),
    ]
    stats, flags = compute_comp_stats(postings)
    assert stats.n_disclosed == 2
    assert stats.disclosure_rate == pytest.approx(0.5)
    assert stats.median is None
    assert stats.p25 is None
    assert stats.p75 is None
    assert any("fewer than 5" in f for f in flags)


def test_outlier_trimming_floor_ceiling_and_quantiles():
    # Floor/ceiling drop implausible entries
    vals = [100.0, 50000.0, 60000.0, 70000.0, 80000.0, 90000.0, 50_000_000.0]
    cleaned, dropped = trim_salary_outliers(vals, "USD")
    assert dropped == 2
    assert cleaned == [50000.0, 60000.0, 70000.0, 80000.0, 90000.0]

    # >= 20 items triggers p1-p99 trimming as well
    twenty_plus = [15_000.0] + [100_000.0] * 25 + [1_500_000.0]
    cleaned_q, dropped_q = trim_salary_outliers(twenty_plus, "USD")
    assert dropped_q == 2
    assert min(cleaned_q) == 100_000.0
    assert max(cleaned_q) == 100_000.0


def test_currency_conversion_with_static_fx():
    postings = [
        _make_posting(str(i), salary_min=1_000_000, salary_max=1_000_000, currency="INR")
        for i in range(5)
    ]
    stats, flags = compute_comp_stats(postings, target_currency="USD")
    expected = convert_currency(1_000_000, "INR", "USD")
    assert stats.currency == "USD"
    assert stats.median == pytest.approx(expected, rel=1e-4)
    assert any("static FX table" in f for f in flags)


def test_skill_merge_dedupes_aliases_once_per_posting():
    p1 = _make_posting("p1")
    p2 = _make_posting("p2")
    batches = [
        BatchResult(
            items=[
                PostingSkills(
                    posting_id="p1",
                    skills=["Postgres", "PostgreSQL", "postgres sql", "MS Excel", "Communication"],
                ),
                PostingSkills(
                    posting_id="p2",
                    skills=["PowerBI", "postgres", "JS"],
                ),
            ]
        )
    ]

    assert normalize_skill("Postgres") == "postgresql"
    assert normalize_skill("postgres sql") == "postgresql"
    assert normalize_skill("MS Excel") == "excel"
    assert normalize_skill("Communication") == ""

    skills, covered = merge_skill_counts([p1, p2], batches)
    assert covered == 2
    by_name = {s.name: s for s in skills}
    assert by_name["postgresql"].count == 2
    assert by_name["postgresql"].share == pytest.approx(1.0)
    assert by_name["excel"].count == 1
    assert by_name["power bi"].count == 1
    assert by_name["javascript"].count == 1
    assert "communication" not in by_name
    assert all(0.0 <= s.share <= 1.0 for s in skills)


def test_compute_demand_stats_recency_and_top_employers():
    ref = datetime(2026, 12, 15, tzinfo=timezone.utc)
    postings = [
        Posting(
            id="1",
            title="Data Analyst",
            company="Alpha",
            location="BLR",
            created=ref - timedelta(days=3),
        ),
        Posting(
            id="2",
            title="Data Analyst",
            company="Alpha",
            location="BLR",
            created=ref - timedelta(days=10),
        ),
        Posting(
            id="3",
            title="Data Analyst",
            company="Beta",
            location="BLR",
            created=ref - timedelta(days=20),
        ),
        Posting(
            id="4",
            title="Data Analyst",
            company="",
            location="BLR",
            created=ref - timedelta(days=25),
        ),
    ]
    demand = compute_demand_stats(postings, api_total=120, as_of=ref)
    assert demand.n_relevant == 4
    assert demand.api_total == 120
    assert demand.pct_last_14d == pytest.approx(50.0)
    assert [(e.name, e.count) for e in demand.top_employers] == [("Alpha", 2), ("Beta", 1)]


def test_hand_verified_five_posting_median_and_outlook_signals():
    # Hand calculation: [60k, 80k, 100k, 120k, 140k] -> P25=80k, Median=100k, P75=120k
    sal_vals = [140000, 60000, 100000, 120000, 80000]
    postings = [
        _make_posting(str(i), salary_min=s, salary_max=s)
        for i, s in enumerate(sal_vals)
    ]
    comp, _ = compute_comp_stats(postings)
    assert comp.p25 == pytest.approx(80000.0)
    assert comp.median == pytest.approx(100000.0)
    assert comp.p75 == pytest.approx(120000.0)

    demand = compute_demand_stats(postings, api_total=5)
    signals = compute_outlook_signals(demand, comp, [])
    assert signals.suggested_rating in {"Favourable", "Competitive", "Hard to fill"}
    assert signals.total_score == (
        signals.volume_score
        + signals.competition_score
        + signals.compensation_score
        + signals.skill_stringency_score
    )
