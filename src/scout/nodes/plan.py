"""Search planning and optional human plan-approval nodes (Phase 4)."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import interrupt

from scout.config import (
    COUNTRY_CURRENCIES,
    ENABLE_PLAN_APPROVAL,
    MAX_DAYS_OLD_LADDER,
    MAX_N,
    TARGET_N,
)
from scout.llm import invoke_structured
from scout.schemas import HiringRequest, ScoutState, SearchPlan

_PLAN_SYSTEM_PROMPT = """You build a concrete Adzuna job search plan (SearchPlan) from a clarified HiringRequest.
Rules:
1. title_variants: provide 2 to 4 realistic, searchable job title variants reflecting `role` and `seniority` (e.g. if seniority is Senior, include "Senior Data Analyst" alongside "Data Analyst" and "Business Analyst"; if Junior/Intern, include "Junior Data Analyst" alongside "Data Analyst"). Keep titles concise (1-4 words) so Adzuna returns strong matches.
2. country_code: 2-letter lowercase Adzuna country code matching the location. Supported codes: {supported_codes}. Default to "us" only if country cannot be inferred.
3. where: clean city or state/region name for Adzuna's `where` parameter WITHOUT country suffix (e.g. "Bangalore" instead of "Bangalore, India"; "Texas" instead of "Texas, USA"; "Austin" instead of "Austin, TX, USA"). Use "" (empty string) for whole-country or location-agnostic searches.
4. max_days_old: set to {default_days}.
5. target_n: set to {default_target_n}.
6. exclude_terms:
   - If seniority mentions "intern" or "entry" or "junior", use [] (or exclude ["senior", "principal", "director"] for intern).
   - If seniority is "Senior" or "Lead / Principal", include ["intern", "internship", "junior"].
   - Otherwise include ["intern", "internship"]."""

_COUNTRY_SUFFIX_RE = re.compile(
    r",\s*(india|usa|united states|u\.s\.a\.|uk|united kingdom|canada|australia|germany|france|singapore|ireland)$",
    re.IGNORECASE,
)


def _clean_where(where: str) -> str:
    cleaned = where.strip()
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in {"whole country", "remote / whole country", "remote", "anywhere", "any"}:
        return ""
    cleaned = _COUNTRY_SUFFIX_RE.sub("", cleaned).strip()
    # Strip trailing ", ST" US state abbreviation if city + state was returned, e.g. "Austin, TX" -> "Austin"
    cleaned = re.sub(r",\s*[A-Z]{2}$", "", cleaned).strip()
    return cleaned


def plan_search(state: ScoutState, *, llm: Any | None = None) -> dict[str, Any]:
    """Generate a structured SearchPlan from the clarified HiringRequest."""
    request = state.get("request") or HiringRequest()
    if isinstance(request, dict):
        request = HiringRequest.model_validate(request)

    supported = ", ".join(sorted(COUNTRY_CURRENCIES.keys()))
    default_days = MAX_DAYS_OLD_LADDER[0]

    notes: list[str] = []
    try:
        plan = invoke_structured(
            SearchPlan,
            [
                SystemMessage(
                    content=_PLAN_SYSTEM_PROMPT.format(
                        supported_codes=supported,
                        default_days=default_days,
                        default_target_n=TARGET_N,
                    )
                ),
                HumanMessage(content=json.dumps(request.model_dump(), separators=(",", ":"))),
            ],
            llm=llm,
        )
    except Exception as exc:
        notes.append(f"Plan LLM failed ({exc}); using deterministic fallback search plan.")
        plan = SearchPlan(
            title_variants=[request.role or "Software Engineer"],
            country_code="us",
            where=_clean_where(request.location.split(",")[0]) if request.location else "",
            max_days_old=default_days,
            target_n=TARGET_N,
            exclude_terms=["intern", "internship"],
        )

    cleaned_variants = [v.strip() for v in plan.title_variants if v and v.strip()]
    if not cleaned_variants and request.role:
        cleaned_variants = [request.role]

    cc = plan.country_code.strip().lower()
    if cc not in COUNTRY_CURRENCIES:
        notes.append(
            f"Assumption (country): unsupported Adzuna country code '{cc}'; defaulted to 'us'."
        )
        cc = "us"

    normalized_plan = SearchPlan(
        title_variants=cleaned_variants,
        country_code=cc,
        where=_clean_where(plan.where),
        max_days_old=plan.max_days_old or default_days,
        target_n=min(plan.target_n or TARGET_N, MAX_N),
        exclude_terms=[t.strip().lower() for t in plan.exclude_terms if t and t.strip()],
    )

    result: dict[str, Any] = {
        "plan": normalized_plan,
        "retries": 0,
        "postings": [],
        "api_total_count": 0,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
    }
    if notes:
        result["run_notes"] = notes
    return result


def approve_plan(
    state: ScoutState,
    *,
    enable_approval: bool | None = None,
) -> dict[str, Any]:
    """Optional HITL #2: pause to let the user approve or edit the SearchPlan."""
    should_pause = ENABLE_PLAN_APPROVAL if enable_approval is None else enable_approval
    if not should_pause:
        return {"plan_approved": True}

    current_plan = state["plan"]
    # No side effects before interrupt() because LangGraph re-runs this node on resume.
    decision = interrupt({"plan": current_plan.model_dump()})

    if decision is None or decision is True:
        return {"plan_approved": True}

    if isinstance(decision, SearchPlan):
        return {
            "plan": decision,
            "plan_approved": True,
            "run_notes": ["Search plan updated by user during approval."],
        }

    if isinstance(decision, dict):
        if "plan" in decision and isinstance(decision["plan"], (dict, SearchPlan)):
            raw_plan = decision["plan"]
            edited = (
                raw_plan
                if isinstance(raw_plan, SearchPlan)
                else SearchPlan.model_validate(raw_plan)
            )
            return {
                "plan": edited,
                "plan_approved": True,
                "run_notes": ["Search plan updated by user during approval."],
            }
        # Support partial edits or direct SearchPlan dict keys
        if set(decision.keys()) & set(SearchPlan.model_fields.keys()):
            merged_data = {**current_plan.model_dump(), **decision}
            edited = SearchPlan.model_validate(merged_data)
            return {
                "plan": edited,
                "plan_approved": True,
                "run_notes": ["Search plan updated by user during approval."],
            }

    return {"plan_approved": True}
