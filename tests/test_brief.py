"""Phase 6 tests: brief validation, confidence rules, evidence IDs, fallback/template, and rendering."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any

import pytest

from scout.nodes.brief import finalize, validate_brief_draft, write_brief
from scout.schemas import (
    BatchResult,
    BriefDraft,
    CompetitorPick,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    Posting,
    PostingSkills,
    QA,
    Recommendations,
    SalaryBand,
    ScoutState,
)
from scout.stats import assemble_market_stats


def _make_sample_postings(n: int) -> tuple[list[Posting], list[BatchResult]]:
    ref = datetime(2026, 12, 15, tzinfo=timezone.utc)
    postings: list[Posting] = []
    batch_items: list[PostingSkills] = []
    for i in range(n):
        has_sal = i < 35 and n >= 35 or (n < 35 and i < max(5, n // 2))
        sal = 100000.0 + (i % 4) * 10000.0 if has_sal else None
        postings.append(
            Posting(
                id=f"p-{i}",
                title="Data Analyst",
                company=f"Company {i % 6}",
                location="Austin, TX",
                created=ref - timedelta(days=3 if i % 2 == 0 else 20),
                description="SQL and Python required. " + ("detail " * 80),
                salary_min=sal,
                salary_max=sal,
                salary_period="annual",
                salary_is_predicted=False,
                currency="USD",
                url=f"https://example.com/{i}",
            )
        )
        skills = ["sql", "python"] if i % 2 == 0 else ["sql"]
        batch_items.append(PostingSkills(posting_id=f"p-{i}", skills=skills))
    return postings, [BatchResult(items=batch_items)]


def _valid_draft(stats: MarketStats) -> BriefDraft:
    return BriefDraft(
        summary=(
            f"Analysed {stats.demand.n_relevant} Data Analyst postings "
            f"(API total {stats.demand.api_total}, {stats.demand.pct_last_14d}% in the last 14 days). "
            f"Median pay is {stats.comp.currency} {stats.comp.median:,.0f} across {stats.comp.n_disclosed} disclosed postings."
        ),
        insights=[
            Insight(
                statement=f"{stats.demand.n_relevant} relevant postings with {stats.demand.pct_last_14d}% posted in the last 14 days.",
                dimension="demand",
                confidence="High",
                n_postings=stats.demand.n_relevant,
            ),
            Insight(
                statement=f"Median annual pay is {stats.comp.currency} {stats.comp.median:,.0f} based on {stats.comp.n_disclosed} postings.",
                dimension="compensation",
                confidence="High",
                n_postings=stats.comp.n_disclosed,
            ),
            Insight(
                statement=f"sql appears in {stats.skills[0].count} postings.",
                dimension="skills",
                confidence="High",  # deliberately High to test snippet downgrade!
                n_postings=stats.skills[0].count,
            ),
        ],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(
                min=stats.comp.p25,
                max=stats.comp.p75,
                currency=stats.comp.currency,
                period=stats.comp.period,
                basis=f"P25-P75 of {stats.comp.n_disclosed} disclosed annualised salaries",
            ),
            top_skills=[s.name for s in stats.skills[:2]],
        ),
        outlook=HiringOutlook(
            rating=stats.outlook_signals.suggested_rating,
            reason=f"Signal score is {stats.outlook_signals.total_score}, indicating a {stats.outlook_signals.suggested_rating} hiring market.",
        ),
    )


def test_validate_brief_draft_rejects_bad_drafts():
    postings, batches = _make_sample_postings(40)
    stats, _ = assemble_market_stats(postings, 100, batches, target_currency="USD")

    # 1. Impossible n_postings > n_relevant
    bad_n = _valid_draft(stats)
    bad_n.insights[0].n_postings = 999
    with pytest.raises(ValueError, match="exceeds n_relevant"):
        validate_brief_draft(bad_n, stats)

    # 2. Invented skill not in stats.skills
    bad_skill = _valid_draft(stats)
    bad_skill.recommendations.top_skills = ["rust"]
    with pytest.raises(ValueError, match="not present in stats.skills"):
        validate_brief_draft(bad_skill, stats)

    # 3. Contradictory outlook rating
    bad_outlook = _valid_draft(stats)
    other_rating = "Hard to fill" if stats.outlook_signals.suggested_rating != "Hard to fill" else "Favourable"
    bad_outlook.outlook.rating = other_rating  # type: ignore[assignment]
    with pytest.raises(ValueError, match="contradicts outlook_signals"):
        validate_brief_draft(bad_outlook, stats)

    # 4. Salary band outside 15% tolerance
    bad_band = _valid_draft(stats)
    bad_band.recommendations.salary_band.max = 999999.0
    with pytest.raises(ValueError, match="tolerance"):
        validate_brief_draft(bad_band, stats)


def test_retry_then_fallback_then_template_path(tmp_path: Path):
    postings, batches = _make_sample_postings(40)
    stats, _ = assemble_market_stats(postings, 100, batches, target_currency="USD")
    state = ScoutState(
        request=HiringRequest(role="Data Analyst", location="Austin, TX", currency="USD"),
        postings=postings,
        batch_results=batches,
        stats=stats,
        retries=0,
        qa_log=[QA(slot="role", question="Which role?", answer="Data Analyst", round=1)],
        run_notes=["Assumption (location): Austin scoped to city."],
    )

    # 1. Retry recovers after validation error on first attempt
    calls = {"n": 0}
    seen_prompts: list[str] = []

    def retry_llm(messages, schema):
        calls["n"] += 1
        seen_prompts.append(str(messages[-1].content))
        draft = _valid_draft(stats)
        if calls["n"] == 1:
            draft.recommendations.top_skills = ["invented_skill"]
        return draft

    res_retry = write_brief(state, llm=retry_llm)
    assert calls["n"] == 2
    assert "not present in stats.skills" in seen_prompts[1]
    assert isinstance(res_retry["brief"], MarketBrief)

    # 2. Primary always fails -> fallback succeeds
    def always_bad(messages, schema):
        bad = _valid_draft(stats)
        bad.insights[0].n_postings = 9999
        return bad

    res_fb = write_brief(
        state,
        llm=always_bad,
        fallback_llm=lambda msgs, sc: _valid_draft(stats),
    )
    assert isinstance(res_fb["brief"], MarketBrief)
    assert "run_notes" not in res_fb  # no template warning needed

    # 3. Both primary and fallback fail -> deterministic template brief with warning
    res_tmpl = write_brief(state, llm=always_bad, fallback_llm=always_bad)
    assert isinstance(res_tmpl["brief"], MarketBrief)
    assert any("deterministic template brief" in w for w in res_tmpl["brief"].run_notes.warnings)

    # 4. Finalize writes brief.json & brief.md
    finalized = finalize({**state, **res_tmpl}, output_dir=tmp_path)
    json_file = tmp_path / "brief.json"
    md_file = tmp_path / "brief.md"
    assert json_file.exists() and md_file.exists()
    reloaded = MarketBrief.model_validate_json(json_file.read_text(encoding="utf-8"))
    assert reloaded == finalized["brief"]


def test_confidence_overwritten_evidence_verified_and_prompt_compact():
    postings, batches = _make_sample_postings(40)
    stats, _ = assemble_market_stats(postings, 100, batches, target_currency="USD")
    captured_prompt_len = {"chars": 0}

    def inspector_llm(messages, schema):
        captured_prompt_len["chars"] = sum(len(str(m.content)) for m in messages)
        # Ensure raw posting descriptions are NOT leaked into brief prompt
        assert "detail detail detail" not in str(messages[-1].content)
        return _valid_draft(stats)

    state = ScoutState(
        request=HiringRequest(role="Data Analyst", location="Austin, TX", currency="USD"),
        postings=postings,
        batch_results=batches,
        stats=stats,
        retries=0,
    )
    res = write_brief(state, llm=inspector_llm)
    brief: MarketBrief = res["brief"]
    assert captured_prompt_len["chars"] < 6000

    valid_ids = {p.id for p in postings}
    by_dim = {ins.dimension: ins for ins in brief.insights}
    # Demand: 40 postings, 0 retries -> High
    assert by_dim["demand"].confidence == "High"
    # Compensation: 35 disclosed, low dispersion (100k-130k -> 1.2x), no comp flag -> High
    assert by_dim["compensation"].confidence == "High"
    # Skills: snippet quality flag forces downgrade from LLM's "High" to "Medium"!
    assert by_dim["skills"].confidence == "Medium"
    for ins in brief.insights:
        assert len(ins.evidence_ids) > 0
        assert all(eid in valid_ids for eid in ins.evidence_ids)


def test_budget_and_company_personalization_in_brief_and_run_notes():
    # Even with no disclosed market salaries, echoing user's stated budget should validate cleanly.
    postings = [
        Posting(
            id=f"np-{i}",
            title="Data Analyst",
            created=datetime(2026, 12, 10, tzinfo=timezone.utc),
        )
        for i in range(12)
    ]
    stats, _ = assemble_market_stats(postings, 12, [], target_currency="USD")
    state = ScoutState(
        request=HiringRequest(
            role="Data Analyst",
            location="Austin, TX",
            seniority="Senior",
            remote="hybrid",
            currency="USD",
            budget="$120,000",
            company_context="Series B fintech startup",
        ),
        postings=postings,
        batch_results=[],
        stats=stats,
        retries=0,
    )

    captured: dict[str, Any] = {}

    def personalized_llm(messages, schema):
        payload = json.loads(str(messages[-1].content))
        captured["request"] = payload["request"]
        captured["work_mode_alignment"] = payload["work_mode_alignment"]
        return BriefDraft(
            summary=(
                "12 postings found for a Series B fintech startup; market pay disclosure is too sparse "
                "to benchmark your $120,000 budget."
            ),
            insights=[
                Insight(statement="12 postings found.", dimension="demand", confidence="Medium", n_postings=12),
                Insight(statement="Pay disclosure is insufficient.", dimension="compensation", confidence="Low", n_postings=12),
            ],
            recommendations=Recommendations(
                job_title="Senior Data Analyst",
                salary_band=SalaryBand(
                    min=None,
                    max=None,
                    currency="USD",
                    period="annual",
                    basis="Insufficient disclosed market pay; target budget $120,000.",
                ),
                top_skills=[],
            ),
            outlook=HiringOutlook(
                rating=stats.outlook_signals.suggested_rating,
                reason="Reflects demand pressure for a Series B fintech startup.",
            ),
        )

    res = write_brief(state, llm=personalized_llm)
    brief: MarketBrief = res["brief"]
    assert captured["request"]["budget"] == "$120,000"
    assert captured["request"]["company_context"] == "Series B fintech startup"
    assert captured["work_mode_alignment"]["requested_mode"] == "hybrid"
    assert any("Personalization (budget): $120,000" in a for a in brief.run_notes.assumptions)
    assert any("Personalization (company): Series B fintech startup" in a for a in brief.run_notes.assumptions)


def test_thin_data_forces_low_confidence_and_summary_caveat():
    postings, batches = _make_sample_postings(8)
    stats, _ = assemble_market_stats(postings, 8, batches, target_currency="USD")
    state = ScoutState(
        request=HiringRequest(role="Data Analyst", location="Austin, TX", currency="USD"),
        postings=postings,
        batch_results=batches,
        stats=stats,
        retries=2,
    )
    res = write_brief(state, llm=lambda msgs, sc: _valid_draft(stats))
    brief: MarketBrief = res["brief"]
    assert brief.summary.startswith("Limited data caveat")
    assert all(ins.confidence == "Low" for ins in brief.insights)


def test_rendered_markdown_sections_and_number_traceability():
    postings, batches = _make_sample_postings(40)
    stats, _ = assemble_market_stats(postings, 100, batches, target_currency="USD")
    state = ScoutState(
        request=HiringRequest(role="Data Analyst", location="Austin, TX", currency="USD"),
        postings=postings,
        batch_results=batches,
        stats=stats,
        retries=0,
    )
    res = write_brief(state, llm=lambda msgs, sc: _valid_draft(stats))
    md = res["brief_markdown"]

    for heading in (
        "## Summary",
        "## Insights",
        "## Recommendations",
        "## Hiring outlook",
        "## Run notes",
    ):
        assert heading in md

    # Collect every legitimate numeric value present in MarketStats + RunNotes
    allowed_numbers: set[float] = {
        float(stats.demand.n_relevant),
        float(stats.demand.api_total),
        float(stats.demand.pct_last_14d),
        round(stats.demand.pct_last_14d, 1),
        float(stats.comp.n_disclosed),
        float(stats.comp.disclosure_rate),
        round(stats.comp.disclosure_rate * 100),
        float(stats.comp.n_predicted_excluded),
        float(res["brief"].run_notes.retries_used),
        float(stats.outlook_signals.total_score),
        float(abs(stats.outlook_signals.total_score)),
        14.0,  # "last 14 days" window label
        25.0,  # P25 label
        75.0,  # P75 label
    }
    for val in (stats.comp.median, stats.comp.p25, stats.comp.p75):
        if val is not None:
            allowed_numbers.add(float(val))
    for s in stats.skills:
        allowed_numbers.add(float(s.count))
        allowed_numbers.add(float(s.share))
    for emp in stats.demand.top_employers:
        allowed_numbers.add(float(emp.count))

    # Strip posting IDs (p-0..p-39) and dates before checking stat numbers
    cleaned_md = re.sub(r"\bp-\d+\b", "", md)
    extracted = [
        float(tok.replace(",", ""))
        for tok in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", cleaned_md)
    ]
    assert extracted
    for num in extracted:
        assert any(abs(num - allowed) < 1e-3 for allowed in allowed_numbers), (
            f"Untraceable number {num} in rendered Markdown"
        )


def test_possible_job_description_in_notes_and_competitor_listings():
    ref = datetime(2026, 12, 14, tzinfo=timezone.utc)
    postings = [
        Posting(
            id="st-1",
            title="Senior Data Analyst",
            company="Stripe",
            location="Bangalore, India",
            created=ref,
            description="Fintech payments analytics with SQL and Python.",
            salary_min=2000000.0,
            salary_max=2400000.0,
            currency="INR",
        ),
        Posting(
            id="st-2",
            title="Lead Analytics Engineer",
            company="Stripe",
            location="Bangalore, India",
            created=ref,
            description="Build payments metrics with dbt and SQL.",
        ),
        Posting(
            id="rz-1",
            title="Data Analyst",
            company="Razorpay",
            location="Bangalore, India",
            created=ref,
            description="Merchant payment insights in Power BI.",
        ),
        Posting(
            id="bk-1",
            title="Store Analyst",
            company="Acme Bakery",
            location="Bangalore, India",
            created=ref,
            description="Retail inventory forecasting.",
        ),
        Posting(
            id="bk-2",
            title="Supply Analyst",
            company="Acme Bakery",
            location="Bangalore, India",
            created=ref,
            description="Supply chain reporting.",
        ),
    ]
    batches = [
        BatchResult(
            items=[
                PostingSkills(posting_id="st-1", skills=["sql", "python"]),
                PostingSkills(posting_id="st-2", skills=["sql", "dbt"]),
                PostingSkills(posting_id="rz-1", skills=["power bi"]),
                PostingSkills(posting_id="bk-1", skills=["excel"]),
                PostingSkills(posting_id="bk-2", skills=["excel"]),
            ]
        )
    ]
    stats, _ = assemble_market_stats(postings, 5, batches, target_currency="INR", as_of=ref)
    state = ScoutState(
        request=HiringRequest(
            role="Data Analyst",
            location="Bangalore, India",
            seniority="Senior",
            remote="hybrid",
            currency="INR",
            company_context="Series B fintech payments startup",
        ),
        postings=postings,
        batch_results=batches,
        stats=stats,
        retries=0,
    )

    def comp_llm(messages, schema):
        payload = json.loads(str(messages[-1].content))
        employer_names = [e["company"] for e in payload["employers_in_listings"]]
        assert "Stripe" in employer_names
        assert "Razorpay" in employer_names
        return BriefDraft(
            summary="5 relevant Data Analyst postings analysed for a Series B fintech payments startup.",
            insights=[
                Insight(statement="5 postings found.", dimension="demand", confidence="Low", n_postings=5),
                Insight(statement="Pay disclosure is insufficient.", dimension="compensation", confidence="Low", n_postings=5),
                Insight(statement="sql is the top skill.", dimension="skills", confidence="Low", n_postings=2),
            ],
            recommendations=Recommendations(
                job_title="Senior Data Analyst",
                salary_band=SalaryBand(min=None, max=None, currency="INR", period="annual", basis="Insufficient pay"),
                top_skills=["sql", "python"],
            ),
            outlook=HiringOutlook(
                rating=stats.outlook_signals.suggested_rating,
                reason="Reflects active fintech competition.",
            ),
            competitor_picks=[
                CompetitorPick(company="Stripe", note="Direct global payments peer hiring analytics talent."),
                CompetitorPick(company="Razorpay", note="Domestic fintech payments competitor in Bangalore."),
            ],
        )

    res = write_brief(state, llm=comp_llm)
    brief: MarketBrief = res["brief"]
    md: str = res["brief_markdown"]

    assert "Title: Senior Data Analyst (hybrid) — Bangalore, India" in brief.run_notes.suggested_job_description
    assert "### Possible Job Description" in md
    assert len(brief.competitor_insights) == 2
    by_comp = {c.company: c for c in brief.competitor_insights}
    assert by_comp["Stripe"].posting_count == 2
    assert by_comp["Stripe"].evidence_ids == ["st-1", "st-2"]
    assert "INR 2,200,000 / annual" in by_comp["Stripe"].pay_summary
    assert by_comp["Razorpay"].posting_count == 1
    assert "### Competitor Results in Listings" in md
    assert "| Stripe | 2 |" in md
    assert "| Razorpay | 1 |" in md


def test_competitor_pick_must_exist_in_listings_and_empty_match_note():
    ref = datetime(2026, 12, 14, tzinfo=timezone.utc)
    postings = [
        Posting(id="a-1", title="Data Analyst", company="Acme Bakery", created=ref),
        Posting(id="a-2", title="Data Analyst", company="Fresh Mart", created=ref),
    ]
    stats, _ = assemble_market_stats(postings, 2, [], target_currency="USD", as_of=ref)

    bad_draft = BriefDraft(
        summary="2 postings found.",
        insights=[Insight(statement="2 postings found.", dimension="demand", confidence="Low", n_postings=2)],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(min=None, max=None, currency="USD", period="annual", basis="Insufficient"),
            top_skills=[],
        ),
        outlook=HiringOutlook(rating=stats.outlook_signals.suggested_rating, reason="Thin data."),
        competitor_picks=[CompetitorPick(company="HallucinatedCorp", note="Not in postings.")],
    )
    with pytest.raises(ValueError, match="does not exist in retrieved job listings"):
        validate_brief_draft(bad_draft, stats, allowed_employers={"acme bakery", "fresh mart"})

    state = ScoutState(
        request=HiringRequest(
            role="Data Analyst",
            location="Austin, TX",
            company_context="Quantum robotics startup",
        ),
        postings=postings,
        batch_results=[],
        stats=stats,
    )
    empty_comp_draft = bad_draft.model_copy(update={"competitor_picks": []})
    res = write_brief(state, llm=lambda msgs, sc: empty_comp_draft)
    assert res["brief"].competitor_insights == []
    assert "No direct competitors were identified" in res["brief"].run_notes.competitor_note
    assert "No direct competitors were identified" in res["brief_markdown"]
