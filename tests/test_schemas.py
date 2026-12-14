"""Unit tests for Phase 1 Pydantic contracts, validators, and ScoutState."""

from datetime import datetime, timezone
import operator
from typing import get_args, get_origin, get_type_hints

from langgraph.graph.message import add_messages
from pydantic import ValidationError
import pytest

from scout.config import MAX_N
from scout.schemas import (
    BatchResult,
    ClarityAssessment,
    ClarityQuestion,
    CompStats,
    DemandStats,
    EmployerCount,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    OutlookSignals,
    Posting,
    PostingSkills,
    QA,
    Recommendations,
    RunNotesSummary,
    SalaryBand,
    ScoutState,
    SearchPlan,
    SkillStat,
    SlotState,
)


def _sample_question(slot: str = "role") -> ClarityQuestion:
    return ClarityQuestion(
        slot=slot,
        text="Which engineering discipline are you hiring for?",
        options=["Software", "Civil", "Mechanical"],
    )


def test_clarity_assessment_rejects_four_questions():
    with pytest.raises(ValidationError):
        ClarityAssessment(
            is_clear=False,
            questions=[
                _sample_question("role"),
                _sample_question("location"),
                _sample_question("role"),
                _sample_question("location"),
            ],
        )


def test_clarity_assessment_consistency_validators():
    clear = ClarityAssessment(is_clear=True)
    assert clear.questions == []

    unclear = ClarityAssessment(
        is_clear=False,
        questions=[_sample_question("role")],
        ambiguity_reasons=["Broad role term 'Engineer'"],
    )
    assert len(unclear.questions) == 1

    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=True, questions=[_sample_question("role")])

    with pytest.raises(ValidationError):
        ClarityAssessment(is_clear=False, questions=[])


def test_hiring_outlook_rejects_unknown_rating():
    valid = HiringOutlook(
        rating="Competitive",
        reason="Solid posting volume across multiple employers.",
    )
    assert valid.rating == "Competitive"

    with pytest.raises(ValidationError):
        HiringOutlook(rating="Impossible", reason="Invalid rating value.")


def test_insight_rejects_negative_n_postings_and_bad_enums():
    with pytest.raises(ValidationError):
        Insight(
            statement="Python is the top requested skill.",
            dimension="skills",
            confidence="High",
            n_postings=-1,
            evidence_ids=["123"],
        )

    with pytest.raises(ValidationError):
        Insight(
            statement="Invalid confidence tag.",
            dimension="demand",
            confidence="Very High",
            n_postings=10,
        )

    with pytest.raises(ValidationError):
        Insight(
            statement="Invalid dimension.",
            dimension="supply",
            confidence="Low",
            n_postings=5,
        )


def test_hiring_request_normalization():
    req = HiringRequest(
        role="  Data Analyst ",
        location=" Bangalore ",
        seniority="   ",
        remote="hybrid",
        currency=" inr ",
        raw_text=" Data Analyst in Bangalore ",
    )
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.seniority is None
    assert req.remote == "hybrid"
    assert req.currency == "INR"
    assert req.raw_text == "Data Analyst in Bangalore"


def test_search_plan_validation():
    plan = SearchPlan(
        title_variants=["Data Analyst", "Business Analyst"],
        country_code="IN",
        where=" Bangalore ",
        max_days_old=30,
        target_n=100,
        exclude_terms=["intern"],
    )
    assert plan.country_code == "in"
    assert plan.where == "Bangalore"

    with pytest.raises(ValidationError):
        SearchPlan(
            title_variants=[],
            country_code="in",
            where="Bangalore",
        )

    with pytest.raises(ValidationError):
        SearchPlan(
            title_variants=["Data Analyst"],
            country_code="in",
            where="Bangalore",
            target_n=MAX_N + 1,
        )


def test_posting_and_comp_stats_validation():
    posting = Posting(
        id="job-1",
        title="Data Analyst",
        company="Acme",
        location="Bangalore",
        created=datetime(2026, 12, 1, tzinfo=timezone.utc),
        description="SQL and Python required.",
        salary_min=800000.0,
        salary_max=1200000.0,
        salary_period="annual",
        salary_is_predicted=False,
        currency="INR",
        url="https://example.com/job-1",
    )
    assert posting.id == "job-1"

    with pytest.raises(ValidationError):
        Posting(
            id="job-2",
            title="Data Analyst",
            created=datetime(2026, 12, 1, tzinfo=timezone.utc),
            salary_min=1500000.0,
            salary_max=1000000.0,
        )

    with pytest.raises(ValidationError):
        CompStats(
            currency="INR",
            period="annual",
            n_disclosed=10,
            disclosure_rate=0.5,
            p25=120.0,
            median=100.0,
            p75=150.0,
        )

    with pytest.raises(ValidationError):
        SalaryBand(min=200.0, max=100.0, currency="USD", period="annual")


def test_market_stats_and_brief_round_trip():
    stats = MarketStats(
        demand=DemandStats(
            n_relevant=50,
            api_total=200,
            pct_last_14d=62.0,
            top_employers=[EmployerCount(name="Acme Corp", count=8)],
        ),
        comp=CompStats(
            currency="INR",
            period="annual",
            n_disclosed=18,
            disclosure_rate=0.36,
            p25=900000.0,
            median=1200000.0,
            p75=1500000.0,
            n_predicted_excluded=4,
        ),
        skills=[SkillStat(name="sql", count=40, share=0.8)],
        quality_flags=["descriptions are snippets"],
        outlook_signals=OutlookSignals(
            volume_score=1,
            competition_score=0,
            compensation_score=0,
            skill_stringency_score=0,
            total_score=1,
            suggested_rating="Competitive",
            signal_notes=["Moderate volume"],
        ),
    )
    brief = MarketBrief(
        summary="Strong demand for Data Analysts in Bangalore.",
        insights=[
            Insight(
                statement="SQL appears in 80% of analysed postings.",
                dimension="skills",
                confidence="Medium",
                n_postings=40,
                evidence_ids=["job-1", "job-2"],
            )
        ],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(
                min=900000.0,
                max=1500000.0,
                currency="INR",
                period="annual",
                basis="P25-P75 of 18 disclosed annualised salaries",
            ),
            top_skills=["sql"],
        ),
        outlook=HiringOutlook(
            rating="Competitive",
            reason="Healthy posting volume with concentrated demand on SQL.",
        ),
        run_notes=RunNotesSummary(
            questions_asked=[],
            answers=[],
            postings_analysed=50,
            retries_used=0,
            assumptions=["Currency defaulted to INR"],
            warnings=["descriptions are snippets"],
        ),
    )

    stats_reloaded = MarketStats.model_validate_json(stats.model_dump_json())
    brief_reloaded = MarketBrief.model_validate_json(brief.model_dump_json())
    assert stats_reloaded == stats
    assert brief_reloaded == brief

    batch = BatchResult(items=[PostingSkills(posting_id="job-1", skills=["sql"])])
    assert batch.items[0].posting_id == "job-1"

    slot = SlotState(
        name="role",
        value="Data Analyst",
        status="resolved",
        candidates=[],
        blocking=True,
    )
    qa = QA(slot="role", question="Which role?", answer="Data Analyst", round=1)
    assert slot.blocking and qa.round == 1


def test_scout_state_fields_and_reducers():
    hints = get_type_hints(ScoutState, include_extras=True)
    expected_keys = {
        "request",
        "slots",
        "clarity",
        "qa_log",
        "clarify_rounds",
        "plan",
        "plan_approved",
        "messages",
        "postings",
        "api_total_count",
        "retries",
        "fetch_errors",
        "batch_results",
        "stats",
        "brief",
        "brief_markdown",
        "run_notes",
    }
    assert set(hints.keys()) == expected_keys

    # Verify Annotated reducers match PRD Section 2.2
    for field in ("qa_log", "fetch_errors", "batch_results", "run_notes"):
        ann = hints[field]
        assert get_origin(ann).__name__ == "Annotated"
        assert get_args(ann)[1] is operator.add

    msg_ann = hints["messages"]
    assert get_origin(msg_ann).__name__ == "Annotated"
    assert get_args(msg_ann)[1] is add_messages
