"""Brief synthesis, validation, code-owned confidence/evidence, and artifact output (Phase 6)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import (
    BRIEF_MODEL,
    FALLBACK_MODEL,
    HIGH_CONFIDENCE_MAX_DISPERSION,
    HIGH_CONFIDENCE_MIN_POSTINGS,
    HIGH_CONFIDENCE_MIN_SKILL_SHARE,
    LLM_MAX_VALIDATION_RETRIES,
    MEDIUM_CONFIDENCE_MIN_POSTINGS,
    SALARY_BAND_TOLERANCE,
)
from scout.llm import invoke_structured
from scout.render import render_brief_markdown
from scout.schemas import (
    BatchResult,
    BriefDraft,
    CompetitorMatch,
    CompetitorPick,
    ConfidenceLevel,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    MarketStats,
    Posting,
    Recommendations,
    RunNotesSummary,
    SalaryBand,
    ScoutState,
)
from scout.stats import annualise_amount, normalize_skill, posting_midpoint_salary

_BRIEF_SYSTEM_PROMPT = """You write an executive Talent Market Brief from pre-computed MarketStats JSON.
Strict grounding rules:
1. Use ONLY market numbers that appear in the provided MarketStats JSON or work_mode_alignment. Never invent, estimate, or alter any count, percentage, share, or market salary number.
2. summary: write 2-3 concise, specific sentences covering demand volume, compensation disclosure/median (if available), top skill signal, and alignment with the requested seniority and work mode.
3. insights: produce 3 to 5 Insight entries covering "demand", "compensation", and "skills".
   - Set Insight.n_postings <= stats.demand.n_relevant.
   - If stats.comp.median is null (too few disclosed salaries), state that market pay disclosure is insufficient and do NOT fabricate market salary amounts.
   - Leave evidence_ids=[] (code attaches verified posting IDs).
4. recommendations:
   - job_title: clean target role title from the request (incorporating seniority if specified).
   - salary_band: if stats.comp.p25 and stats.comp.p75 are present, set min=stats.comp.p25, max=stats.comp.p75, currency=stats.comp.currency, period=stats.comp.period, and state the basis (e.g. "P25-P75 of N disclosed annualised salaries"). If p25/p75 are null, set min=null and max=null.
   - top_skills: choose up to 5 skill names strictly from stats.skills (exact lowercase names from stats.skills; [] if stats.skills is empty).
5. outlook:
   - rating MUST equal stats.outlook_signals.suggested_rating ("Favourable", "Competitive", or "Hard to fill").
   - reason: one concise sentence anchored in stats.outlook_signals.signal_notes (note this reflects demand-side pressure, not talent supply).
6. suggested_job_description: write a concise, ready-to-use draft job description (Role Summary, Key Responsibilities, Required Skills strictly from stats.skills, and Compensation note) tailored to `request` without inventing unverified years-of-experience or arbitrary percentages.
7. Personalization & Competitors (when `request.budget` or `request.company_context` is non-null):
   - If `request.budget` is provided, benchmark that budget qualitatively/comparatively against `stats.comp` (or note that market disclosure is too sparse to benchmark the budget) in summary/recommendations without altering `salary_band` bounds.
   - If `request.company_context` is provided, tailor the summary, recommendations, and outlook reason to that company's stage, industry, and positioning.
   - For `competitor_picks`: inspect `employers_in_listings` and pick up to 5 companies that are plausible competitors or direct industry peers for `request.company_context` (return [] if none match or if `employers_in_listings` is null). ONLY choose exact `company` names present in `employers_in_listings`."""


def validate_brief_draft(
    draft: BriefDraft,
    stats: MarketStats,
    *,
    budget: str | None = None,
    allowed_employers: set[str] | None = None,
) -> None:
    """Validate LLM BriefDraft against deterministic MarketStats; raise ValueError on mismatch."""
    n_relevant = stats.demand.n_relevant
    for ins in draft.insights:
        if ins.n_postings > n_relevant:
            raise ValueError(
                f"Insight n_postings ({ins.n_postings}) exceeds n_relevant ({n_relevant})."
            )

    band = draft.recommendations.salary_band
    if band.currency.strip().upper() != stats.comp.currency.strip().upper():
        raise ValueError(
            f"SalaryBand currency ({band.currency}) must match stats.comp.currency ({stats.comp.currency})."
        )
    if band.period != stats.comp.period:
        raise ValueError(
            f"SalaryBand period ({band.period}) must match stats.comp.period ({stats.comp.period})."
        )

    if stats.comp.p25 is not None and stats.comp.p75 is not None:
        if band.min is None or band.max is None:
            raise ValueError(
                "SalaryBand min/max must be provided when stats.comp.p25 and p75 exist."
            )
        low_limit = stats.comp.p25 * (1.0 - SALARY_BAND_TOLERANCE)
        high_limit = stats.comp.p75 * (1.0 + SALARY_BAND_TOLERANCE)
        if band.min < low_limit or band.max > high_limit:
            raise ValueError(
                f"SalaryBand [{band.min}, {band.max}] falls outside {int(SALARY_BAND_TOLERANCE * 100)}% tolerance of P25-P75 [{stats.comp.p25}, {stats.comp.p75}]."
            )
    else:
        if band.min is not None or band.max is not None:
            raise ValueError(
                "SalaryBand min/max must be null when stats.comp has insufficient disclosed salaries."
            )
        money_claim_re = re.compile(r"(?:\$|USD|INR|GBP|EUR|AUD|CAD|SGD)\s*\d[\d,]*(?:\.\d+)?", re.IGNORECASE)
        summary_to_check = draft.summary.replace(budget, "") if budget else draft.summary
        if money_claim_re.search(summary_to_check):
            raise ValueError(
                "Summary must not state monetary compensation figures when disclosed pay is insufficient."
            )
        for ins in draft.insights:
            stmt_to_check = ins.statement.replace(budget, "") if budget else ins.statement
            if ins.dimension == "compensation" and money_claim_re.search(stmt_to_check):
                raise ValueError(
                    "Compensation insight must not state monetary figures when disclosed pay is insufficient."
                )

    allowed_skills = {s.name.strip().lower() for s in stats.skills}
    for skill in draft.recommendations.top_skills:
        if skill.strip().lower() not in allowed_skills:
            raise ValueError(
                f"Recommended skill {skill!r} is not present in stats.skills ({sorted(allowed_skills)})."
            )

    expected_rating = stats.outlook_signals.suggested_rating
    if draft.outlook.rating != expected_rating:
        raise ValueError(
            f"Outlook rating {draft.outlook.rating!r} contradicts outlook_signals ({expected_rating!r})."
        )

    if draft.competitor_picks:
        valid_emp = allowed_employers or set()
        for pick in draft.competitor_picks:
            if pick.company.strip().lower() not in valid_emp:
                raise ValueError(
                    f"Competitor pick {pick.company!r} does not exist in retrieved job listings."
                )


def _skill_posting_index(
    postings: list[Posting],
    batch_results: list[BatchResult],
) -> dict[str, list[str]]:
    valid_ids = {p.id for p in postings}
    index: dict[str, list[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for batch in batch_results:
        for item in batch.items:
            if item.posting_id not in valid_ids:
                continue
            for raw in item.skills:
                norm = normalize_skill(raw)
                if not norm:
                    continue
                pair = (norm, item.posting_id)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    index.setdefault(norm, []).append(item.posting_id)
    return index


def _posting_skills_lookup(batch_results: list[BatchResult]) -> dict[str, list[str]]:
    by_id: dict[str, list[str]] = {}
    for batch in batch_results:
        for item in batch.items:
            norms = [normalize_skill(s) for s in item.skills]
            cleaned = [s for s in norms if s]
            if cleaned:
                by_id[item.posting_id] = cleaned
    return by_id


def _build_employer_profiles(
    postings: list[Posting],
    batch_results: list[BatchResult],
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Summarize real named employers present in the retrieved postings."""
    skills_by_id = _posting_skills_lookup(batch_results)
    grouped: dict[str, list[Posting]] = {}
    for p in postings:
        comp = p.company.strip()
        if comp:
            grouped.setdefault(comp, []).append(p)

    sorted_groups = sorted(
        grouped.items(),
        key=lambda kv: (-len(kv[1]), kv[0].lower()),
    )[:limit]

    profiles: list[dict[str, Any]] = []
    for company, items in sorted_groups:
        roles = list(dict.fromkeys(p.title.strip() for p in items if p.title.strip()))[:4]
        skill_counts: Counter[str] = Counter()
        for p in items:
            for sk in set(skills_by_id.get(p.id, [])):
                skill_counts[sk] += 1
        top_skills = [name for name, _ in skill_counts.most_common(5)]

        disclosed_vals: list[float] = []
        ccy = items[0].currency
        for p in items:
            if not p.salary_is_predicted:
                mid = posting_midpoint_salary(p)
                if mid is not None:
                    disclosed_vals.append(annualise_amount(mid, p.salary_period))
                    ccy = p.currency

        if disclosed_vals:
            low, high = min(disclosed_vals), max(disclosed_vals)
            if abs(high - low) < 1e-2:
                pay_summary = f"{ccy} {int(round(low)):,} / annual"
            else:
                pay_summary = f"{ccy} {int(round(low)):,} - {int(round(high)):,} / annual"
        else:
            pay_summary = "Pay not disclosed"

        snippet = next((p.description[:140].strip() for p in items if p.description.strip()), "")
        profiles.append(
            {
                "company": company,
                "posting_count": len(items),
                "roles": roles,
                "skills": top_skills,
                "pay_summary": pay_summary,
                "evidence_ids": [p.id for p in items[:3]],
                "snippet_sample": snippet,
            }
        )
    return profiles


def _resolve_competitor_insights(
    picks: list[CompetitorPick],
    employer_profiles: list[dict[str, Any]],
) -> list[CompetitorMatch]:
    by_lower = {prof["company"].lower(): prof for prof in employer_profiles}
    seen: set[str] = set()
    matches: list[CompetitorMatch] = []

    for pick in picks:
        key = pick.company.strip().lower()
        if key in by_lower and key not in seen:
            seen.add(key)
            prof = by_lower[key]
            matches.append(
                CompetitorMatch(
                    company=prof["company"],
                    posting_count=prof["posting_count"],
                    roles=prof["roles"],
                    skills=prof["skills"],
                    pay_summary=prof["pay_summary"],
                    note=pick.note.strip(),
                    evidence_ids=prof["evidence_ids"],
                )
            )
    return matches


def build_possible_job_description(
    request: HiringRequest,
    stats: MarketStats,
    recommendations: Recommendations,
) -> str:
    """Build a concise, data-grounded draft job description for Run notes."""
    title = recommendations.job_title or request.role or "Target Role"
    seniority = f"{request.seniority} " if request.seniority and request.seniority.lower() not in title.lower() else ""
    mode = f" ({request.remote})" if request.remote else ""
    location = request.location or "Target Market"
    company_phrase = (
        f" for {request.company_context}"
        if request.company_context
        else ""
    )

    skills_list = recommendations.top_skills or [s.name for s in stats.skills[:5]]
    skills_line = ", ".join(skills_list) if skills_list else "Role-specific domain fundamentals"

    band = recommendations.salary_band
    if band.min is not None and band.max is not None:
        comp_line = (
            f"Compensation range: {band.currency} {int(round(band.min)):,} to "
            f"{band.currency} {int(round(band.max)):,} / {band.period}."
        )
    elif request.budget:
        comp_line = f"Target compensation budget: {request.budget}."
    else:
        comp_line = "Compensation: Competitive, aligned with market benchmarks."

    return "\n".join(
        [
            f"Title: {seniority}{title}{mode} — {location}",
            f"Overview: Seeking a {seniority}{title}{company_phrase} to deliver core analytics, engineering, and cross-functional execution.",
            f"Core Responsibilities: Design and deliver scalable {title} deliverables, collaborate with stakeholders, and maintain high quality standards.",
            f"Key Skills & Tools: {skills_line}.",
            comp_line,
        ]
    )


def _compute_confidence(
    dimension: str,
    n_supporting: int,
    stats: MarketStats,
    retries: int,
    *,
    skill_share: float = 0.0,
) -> ConfidenceLevel:
    if stats.demand.n_relevant < MEDIUM_CONFIDENCE_MIN_POSTINGS:
        return "Low"
    if n_supporting < MEDIUM_CONFIDENCE_MIN_POSTINGS:
        return "Low"

    if dimension == "skills":
        snippets_only = any("snippet" in f.lower() for f in stats.quality_flags)
        if snippets_only:
            return "Medium"
        if (
            n_supporting >= HIGH_CONFIDENCE_MIN_POSTINGS
            and skill_share >= HIGH_CONFIDENCE_MIN_SKILL_SHARE
        ):
            return "High"
        return "Medium"

    if dimension == "compensation":
        if stats.comp.median is None or stats.comp.n_disclosed < MEDIUM_CONFIDENCE_MIN_POSTINGS:
            return "Low"
        dispersion = (
            stats.comp.p75 / stats.comp.p25
            if stats.comp.p25 and stats.comp.p75 and stats.comp.p25 > 0
            else 999.0
        )
        comp_flag = (
            stats.comp.n_predicted_excluded > 0
            or stats.comp.disclosure_rate < 0.25
            or any(
                any(kw in f.lower() for kw in ("fx", "outlier", "predicted"))
                for f in stats.quality_flags
            )
        )
        if (
            stats.comp.n_disclosed >= HIGH_CONFIDENCE_MIN_POSTINGS
            and dispersion <= HIGH_CONFIDENCE_MAX_DISPERSION
            and not comp_flag
        ):
            return "High"
        return "Medium"

    # dimension == "demand"
    if stats.demand.n_relevant >= HIGH_CONFIDENCE_MIN_POSTINGS and retries == 0:
        return "High"
    return "Medium"


def _attach_code_fields_to_insights(
    insights: list[Insight],
    stats: MarketStats,
    postings: list[Posting],
    batch_results: list[BatchResult],
    retries: int,
) -> list[Insight]:
    all_ids = [p.id for p in postings]
    disclosed_ids = [
        p.id
        for p in postings
        if not p.salary_is_predicted
        and (p.salary_min is not None or p.salary_max is not None)
    ]
    skill_idx = _skill_posting_index(postings, batch_results)

    final_insights: list[Insight] = []
    for ins in insights:
        if ins.dimension == "demand":
            n_sup = stats.demand.n_relevant
            ev_ids = all_ids[:5]
            conf = _compute_confidence("demand", n_sup, stats, retries)
        elif ins.dimension == "compensation":
            if stats.comp.median is not None:
                n_sup = stats.comp.n_disclosed
                ev_ids = (disclosed_ids or all_ids)[:5]
            else:
                n_sup = stats.demand.n_relevant
                ev_ids = all_ids[:5]
            conf = _compute_confidence("compensation", n_sup, stats, retries)
        else:
            stmt_lower = ins.statement.lower()
            matched = [s for s in stats.skills if s.name.lower() in stmt_lower]
            if matched:
                primary = matched[0]
                n_sup = primary.count
                share = primary.share
                ev_ids = skill_idx.get(primary.name.lower(), all_ids)[:5]
            elif stats.skills:
                primary = stats.skills[0]
                n_sup = min(ins.n_postings or primary.count, stats.demand.n_relevant)
                share = primary.share
                ev_ids = skill_idx.get(primary.name.lower(), all_ids)[:5]
            else:
                n_sup = min(ins.n_postings, stats.demand.n_relevant)
                share = 0.0
                ev_ids = all_ids[:5]
            conf = _compute_confidence("skills", n_sup, stats, retries, skill_share=share)

        final_insights.append(
            Insight(
                statement=ins.statement,
                dimension=ins.dimension,
                confidence=conf,
                n_postings=n_sup,
                evidence_ids=ev_ids,
            )
        )
    return final_insights


def _build_run_notes_summary(
    state: ScoutState,
    stats: MarketStats,
    extra_warnings: list[str],
    *,
    suggested_job_description: str = "",
    competitor_note: str = "",
) -> RunNotesSummary:
    qa_log = list(state.get("qa_log") or [])
    notes = list(state.get("run_notes") or [])
    errors = list(state.get("fetch_errors") or [])
    retries = int(state.get("retries", 0))

    assumptions = [n for n in notes if n.startswith("Assumption")]
    request = state.get("request")
    if isinstance(request, dict):
        request = HiringRequest.model_validate(request)
    if isinstance(request, HiringRequest):
        if request.budget:
            assumptions.append(f"Personalization (budget): {request.budget}")
        if request.company_context:
            assumptions.append(f"Personalization (company): {request.company_context}")
    other_notes = [n for n in notes if not n.startswith("Assumption")]
    warnings = list(dict.fromkeys([*stats.quality_flags, *other_notes, *errors, *extra_warnings]))

    return RunNotesSummary(
        questions_asked=[qa.question for qa in qa_log],
        answers=[qa.answer for qa in qa_log],
        postings_analysed=stats.demand.n_relevant,
        retries_used=retries,
        assumptions=assumptions,
        warnings=warnings,
        suggested_job_description=suggested_job_description,
        competitor_note=competitor_note,
    )


def build_template_brief_draft(request: HiringRequest, stats: MarketStats) -> BriefDraft:
    """Deterministic fallback BriefDraft built purely from MarketStats."""
    role = request.role or "Requested Role"
    loc = request.location or "Target Market"
    n_rel = stats.demand.n_relevant

    if stats.comp.median is not None:
        comp_phrase = (
            f"Disclosed annual pay (n={stats.comp.n_disclosed}) shows median "
            f"{stats.comp.currency} {stats.comp.median:,.0f} (P25 {stats.comp.p25:,.0f} to P75 {stats.comp.p75:,.0f})."
        )
        basis = f"P25-P75 of {stats.comp.n_disclosed} disclosed annualised salaries"
    else:
        comp_phrase = (
            f"Only {stats.comp.n_disclosed} postings disclosed verified pay, so salary percentiles are omitted."
        )
        basis = "Insufficient disclosed salaries (<5)."

    top_skill_names = [s.name for s in stats.skills[:5]]
    skills_phrase = (
        f"Top requested skills include {', '.join(top_skill_names)}."
        if top_skill_names
        else "No recurring technical skills met frequency thresholds in snippets."
    )

    personalization_parts: list[str] = []
    if request.budget:
        personalization_parts.append(f"Target budget: {request.budget}.")
    if request.company_context:
        personalization_parts.append(f"Tailored for {request.company_context}.")
    personalization_phrase = (" " + " ".join(personalization_parts)) if personalization_parts else ""

    summary = (
        f"Analysed {n_rel} relevant {role} postings in {loc} "
        f"(API total: {stats.demand.api_total}, {stats.demand.pct_last_14d}% posted in the last 14 days). "
        f"{comp_phrase} {skills_phrase}{personalization_phrase}"
    )

    insights = [
        Insight(
            statement=(
                f"{n_rel} relevant postings analysed out of {stats.demand.api_total} total listings, "
                f"with {stats.demand.pct_last_14d}% posted within the last 14 days."
            ),
            dimension="demand",
            confidence="Low",
            n_postings=n_rel,
            evidence_ids=[],
        ),
        Insight(
            statement=comp_phrase,
            dimension="compensation",
            confidence="Low",
            n_postings=stats.comp.n_disclosed if stats.comp.median is not None else n_rel,
            evidence_ids=[],
        ),
    ]
    if stats.skills:
        top = stats.skills[0]
        insights.append(
            Insight(
                statement=(
                    f"{top.name} is the most frequent skill, appearing in {top.count} of {n_rel} postings "
                    f"(share {top.share:.2f})."
                ),
                dimension="skills",
                confidence="Low",
                n_postings=top.count,
                evidence_ids=[],
            )
        )

    recs = Recommendations(
        job_title=role,
        salary_band=SalaryBand(
            min=stats.comp.p25,
            max=stats.comp.p75,
            currency=stats.comp.currency,
            period=stats.comp.period,
            basis=basis,
        ),
        top_skills=top_skill_names,
    )
    return BriefDraft(
        summary=summary,
        insights=insights,
        recommendations=recs,
        outlook=HiringOutlook(
            rating=stats.outlook_signals.suggested_rating,
            reason=(
                f"Demand-side signals score {stats.outlook_signals.total_score} "
                f"({stats.outlook_signals.suggested_rating}); reflects hiring pressure rather than talent supply."
            ),
        ),
        suggested_job_description=build_possible_job_description(request, stats, recs),
    )


def write_brief(
    state: ScoutState,
    *,
    llm: Any | None = None,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Synthesize a validated MarketBrief from MarketStats with code-assigned confidence & evidence."""
    postings = [
        p if isinstance(p, Posting) else Posting.model_validate(p)
        for p in (state.get("postings") or [])
    ]
    if not postings or "stats" not in state:
        return {}

    request = state.get("request") or HiringRequest()
    if isinstance(request, dict):
        request = HiringRequest.model_validate(request)
    stats = state["stats"]
    if isinstance(stats, dict):
        stats = MarketStats.model_validate(stats)
    batch_results = [
        br if isinstance(br, BatchResult) else BatchResult.model_validate(br)
        for br in (state.get("batch_results") or [])
    ]
    retries = int(state.get("retries", 0))

    work_mode_alignment = None
    if request.remote:
        mode = request.remote.lower()
        matching = sum(
            1
            for p in postings
            if mode in p.title.lower() or mode in p.description.lower()
        )
        work_mode_alignment = {
            "requested_mode": request.remote,
            "matching_postings": matching,
            "total_postings": len(postings),
        }

    employer_profiles = (
        _build_employer_profiles(postings, batch_results)
        if request.company_context
        else []
    )
    allowed_employers = {prof["company"].lower() for prof in employer_profiles}

    # Compact prompt: MarketStats JSON + sample posting titles + employer summary when company_context is set.
    prompt_payload = {
        "request": {
            "role": request.role,
            "location": request.location,
            "seniority": request.seniority,
            "remote": request.remote,
            "currency": request.currency,
            "budget": request.budget,
            "company_context": request.company_context,
        },
        "work_mode_alignment": work_mode_alignment,
        "sample_titles": [p.title for p in postings[:8]],
        "employers_in_listings": employer_profiles or None,
        "stats": stats.model_dump(),
    }

    extra_warnings: list[str] = []
    try:
        draft = invoke_structured(
            BriefDraft,
            [
                SystemMessage(content=_BRIEF_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(prompt_payload, separators=(",", ":"))),
            ],
            primary_model=BRIEF_MODEL,
            fallback_model=FALLBACK_MODEL,
            max_retries=LLM_MAX_VALIDATION_RETRIES,
            llm=llm,
            fallback_llm=fallback_llm,
            validator=lambda d: validate_brief_draft(
                d,
                stats,
                budget=request.budget,
                allowed_employers=allowed_employers,
            ),
        )
    except Exception as exc:
        extra_warnings.append(
            f"Brief LLM validation/fallback failed ({exc}); generated deterministic template brief."
        )
        draft = build_template_brief_draft(request, stats)

    summary = draft.summary.strip()
    if stats.demand.n_relevant < MEDIUM_CONFIDENCE_MIN_POSTINGS and "limited" not in summary.lower():
        summary = (
            f"Limited data caveat (only {stats.demand.n_relevant} relevant postings analysed): "
            f"{summary}"
        )

    final_insights = _attach_code_fields_to_insights(
        draft.insights,
        stats,
        postings,
        batch_results,
        retries,
    )
    normalized_top_skills = [
        s.strip().lower()
        for s in draft.recommendations.top_skills
        if s.strip().lower() in {sk.name.lower() for sk in stats.skills}
    ]
    final_recs = Recommendations(
        job_title=draft.recommendations.job_title,
        salary_band=draft.recommendations.salary_band,
        top_skills=normalized_top_skills,
    )

    possible_jd = (
        draft.suggested_job_description.strip()
        or build_possible_job_description(request, stats, final_recs)
    )

    competitor_insights = (
        _resolve_competitor_insights(draft.competitor_picks, employer_profiles)
        if request.company_context
        else []
    )
    competitor_note = ""
    if request.company_context:
        if competitor_insights:
            competitor_note = (
                f"Identified {len(competitor_insights)} competitor/peer employer(s) "
                "present in the retrieved job listings."
            )
        else:
            competitor_note = (
                "No direct competitors were identified among the named employers "
                "in the retrieved job listings."
            )

    run_notes_summary = _build_run_notes_summary(
        state,
        stats,
        extra_warnings,
        suggested_job_description=possible_jd,
        competitor_note=competitor_note,
    )

    brief = MarketBrief(
        summary=summary,
        insights=final_insights,
        recommendations=final_recs,
        outlook=draft.outlook,
        competitor_insights=competitor_insights,
        run_notes=run_notes_summary,
    )
    markdown = render_brief_markdown(brief)

    result: dict[str, Any] = {
        "brief": brief,
        "brief_markdown": markdown,
    }
    if extra_warnings:
        result["run_notes"] = extra_warnings
    return result


def finalize(
    state: ScoutState,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Write brief.json and brief.md to outputs/<timestamp>/ and handle 0-posting safe exit."""
    postings = state.get("postings") or []
    brief = state.get("brief")
    md = state.get("brief_markdown")

    if brief is None or not md:
        request = state.get("request") or HiringRequest()
        if isinstance(request, dict):
            request = HiringRequest.model_validate(request)
        qa_log = list(state.get("qa_log") or [])
        notes = list(state.get("run_notes") or [])
        errors = list(state.get("fetch_errors") or [])
        retries = int(state.get("retries", 0))

        warnings = list(dict.fromkeys([*notes, *errors]))
        if not request.role and not request.location:
            summary = (
                "Could not interpret a valid job role and location from your request. "
                "Please specify a target job role and location (for example: 'Data Analyst, Bangalore')."
            )
            default_warnings = warnings or ["Unrecoverable empty or unrecognized hiring request."]
        else:
            summary = (
                f"Could not produce a market brief for '{request.role or 'requested role'}' "
                f"in '{request.location or 'requested location'}': {len(postings)} relevant postings were retrieved."
            )
            default_warnings = warnings or ["No postings returned by Adzuna API."]
        brief = MarketBrief(
            summary=summary,
            insights=[],
            recommendations=Recommendations(
                job_title=request.role or "Requested Role",
                salary_band=SalaryBand(
                    min=None,
                    max=None,
                    currency=request.currency or "USD",
                    period="annual",
                    basis="No postings retrieved; salary band unavailable.",
                ),
                top_skills=[],
            ),
            outlook=HiringOutlook(
                rating="Hard to fill",
                reason="Insufficient job posting data returned to evaluate market conditions.",
            ),
            run_notes=RunNotesSummary(
                questions_asked=[qa.question for qa in qa_log],
                answers=[qa.answer for qa in qa_log],
                postings_analysed=len(postings),
                retries_used=retries,
                assumptions=[n for n in notes if n.startswith("Assumption")],
                warnings=default_warnings,
            ),
        )
        md = render_brief_markdown(brief)

    target_dir = (
        output_dir
        if output_dir is not None
        else Path("outputs") / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (target_dir / "brief.md").write_text(md, encoding="utf-8")

    return {"brief": brief, "brief_markdown": md}
