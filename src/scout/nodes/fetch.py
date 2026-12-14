"""Job fetching agent, deterministic collect/relevance gate, broaden loop, and routers."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from scout.config import (
    MAX_BROADEN_RETRIES,
    MAX_DAYS_OLD_LADDER,
    MAX_N,
    MIN_POSTINGS,
)
from scout.llm import get_chat_model
from scout.schemas import HiringRequest, Posting, ScoutState, SearchPlan
from scout.tools.adzuna import dedupe_postings, search_jobs

_FETCH_SYSTEM_PROMPT = """You are a job-search tool caller.
Given a SearchPlan and optional request work mode (`remote`), call `search_jobs` once for each title in `title_variants` using the exact `where`, `country_code`, and `max_days_old` from the plan, and `max_results` set to the requested per-variant limit.
If `remote` is "remote", pass `what_or="remote"` so Adzuna prioritizes remote-capable listings; otherwise omit `what_or`.
When `search_jobs` ToolMessage results are already present in the conversation for this round, do NOT call `search_jobs` again; reply concisely that fetching is complete."""

_MODIFIER_WORDS: set[str] = {
    "a",
    "an",
    "and",
    "or",
    "the",
    "of",
    "in",
    "for",
    "to",
    "with",
    "at",
    "by",
    "on",
    "sr",
    "jr",
    "senior",
    "junior",
    "mid",
    "mid-level",
    "entry",
    "entry-level",
    "lead",
    "staff",
    "principal",
    "associate",
    "intern",
    "internship",
    "trainee",
    "assistant",
    "specialist",
    "manager",
    "head",
    "director",
    "vp",
    "i",
    "ii",
    "iii",
    "iv",
    "v",
}

_SYNONYM_EXPANSIONS: dict[str, list[str]] = {
    "data analyst": ["Business Intelligence Analyst", "Reporting Analyst", "Analytics Specialist"],
    "business analyst": ["Systems Business Analyst", "Operations Analyst", "Product Analyst"],
    "financial analyst": ["FP&A Analyst", "Investment Analyst", "Corporate Finance Analyst"],
    "security analyst": ["Cybersecurity Analyst", "SOC Analyst", "Information Security Analyst"],
    "software engineer": ["Software Developer", "Backend Engineer", "Application Developer"],
    "systems engineer": ["System Administrator", "Infrastructure Engineer", "Site Reliability Engineer"],
    "civil engineer": ["Structural Engineer", "Site Engineer", "Construction Engineer"],
    "mechanical engineer": ["Design Engineer", "Manufacturing Engineer", "CAD Engineer"],
    "electrical engineer": ["Controls Engineer", "Electronics Engineer", "Power Systems Engineer"],
    "backend developer": ["Backend Engineer", "API Developer", "Python Developer"],
    "frontend developer": ["Frontend Engineer", "UI Developer", "React Developer"],
    "full stack developer": ["Full Stack Engineer", "Web Application Developer", "Software Engineer"],
    "product manager": ["Product Owner", "Technical Product Manager", "Associate Product Manager"],
    "data scientist": ["Machine Learning Engineer", "Applied Scientist", "Quantitative Analyst"],
    "data engineer": ["Analytics Engineer", "ETL Developer", "Big Data Engineer"],
    "devops engineer": ["Site Reliability Engineer", "Platform Engineer", "Cloud Engineer"],
}

_CITY_TO_REGION: dict[str, str] = {
    "pune": "Maharashtra",
    "mumbai": "Maharashtra",
    "bangalore": "Karnataka",
    "bengaluru": "Karnataka",
    "mysore": "Karnataka",
    "hyderabad": "Telangana",
    "chennai": "Tamil Nadu",
    "austin": "Texas",
    "dallas": "Texas",
    "houston": "Texas",
    "san francisco": "California",
    "los angeles": "California",
    "seattle": "Washington",
    "chicago": "Illinois",
    "springfield": "Illinois",
    "new york": "New York",
    "boston": "Massachusetts",
    "london": "Greater London",
    "manchester": "Greater Manchester",
    "toronto": "Ontario",
    "sydney": "New South Wales",
    "melbourne": "Victoria",
}


def fetch_agent(state: ScoutState, *, llm: Any | None = None) -> dict[str, Any]:
    """Invoke the tool-bound LLM to execute SearchPlan queries via search_jobs."""
    plan = state["plan"]
    messages = list(state.get("messages") or [])

    ai_tool_turns = sum(
        1
        for msg in messages
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None)
    )
    has_tool_results = any(isinstance(msg, ToolMessage) for msg in messages)

    # Guard against runaway tool loops in a single round.
    if has_tool_results and ai_tool_turns >= 1:
        return {"messages": [AIMessage(content="Fetch round complete.")]}

    per_variant = max(
        20,
        min(MAX_N, (plan.target_n // max(1, len(plan.title_variants))) + 15),
    )

    request = state.get("request")
    remote_mode = (
        request.remote
        if isinstance(request, HiringRequest)
        else (request.get("remote") if isinstance(request, dict) else None)
    )
    prompt_messages = [
        SystemMessage(content=_FETCH_SYSTEM_PROMPT),
        HumanMessage(
            content=json.dumps(
                {
                    "plan": plan.model_dump(),
                    "remote": remote_mode,
                    "per_variant_max_results": per_variant,
                },
                separators=(",", ":"),
            )
        ),
        *messages,
    ]

    model = llm if llm is not None else get_chat_model()
    bound = model.bind_tools([search_jobs]) if hasattr(model, "bind_tools") else model
    response = bound.invoke(prompt_messages) if hasattr(bound, "invoke") else bound(prompt_messages)
    return {"messages": [response]}


def route_after_fetch(state: ScoutState) -> Literal["tools", "collect"]:
    """Route to ToolNode when fetch_agent emitted tool_calls, else to collect."""
    messages = state.get("messages") or []
    if messages:
        last = messages[-1]
        if getattr(last, "tool_calls", None):
            return "tools"
    return "collect"


def _core_tokens(variants: list[str]) -> set[str]:
    core: set[str] = set()
    fallback: set[str] = set()
    for variant in variants:
        tokens = re.findall(r"[a-z0-9]+", variant.lower())
        fallback.update(tokens)
        core.update(t for t in tokens if t not in _MODIFIER_WORDS and len(t) > 1)
    return core or fallback


def is_relevant_posting(posting: Posting, plan: SearchPlan) -> bool:
    """Deterministic relevance gate: title shares core variant tokens and avoids exclude_terms."""
    title_lower = posting.title.lower()
    for term in plan.exclude_terms:
        cleaned = term.strip().lower()
        if cleaned and re.search(rf"\b{re.escape(cleaned)}\b", title_lower):
            return False

    title_tokens = set(re.findall(r"[a-z0-9]+", title_lower))
    variant_tokens = _core_tokens(plan.title_variants)
    return bool(title_tokens & variant_tokens)


def collect(
    state: ScoutState,
    *,
    min_postings: int = MIN_POSTINGS,
) -> dict[str, Any]:
    """Read ToolMessage artifacts, dedupe, filter by title relevance, and reset scratchpad."""
    plan = state["plan"]
    existing = list(state.get("postings") or [])
    messages = list(state.get("messages") or [])
    retries = int(state.get("retries", 0))

    new_postings: list[Posting] = []
    new_errors: list[str] = []
    round_api_total = 0

    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue

        try:
            summary = json.loads(msg.content) if isinstance(msg.content, str) else {}
        except ValueError:
            summary = {}

        if isinstance(summary, dict):
            if summary.get("status") == "error":
                err = str(summary.get("error") or "Adzuna tool error")
                new_errors.append(err)
            round_api_total = max(round_api_total, int(summary.get("api_total_count") or 0))

        artifact = getattr(msg, "artifact", None) or []
        if isinstance(artifact, list):
            for raw in artifact:
                try:
                    posting = raw if isinstance(raw, Posting) else Posting.model_validate(raw)
                    new_postings.append(posting)
                except Exception:
                    continue

    merged = dedupe_postings(existing + new_postings)
    relevant = [p for p in merged if is_relevant_posting(p, plan)][:MAX_N]
    api_total_count = max(int(state.get("api_total_count", 0)), round_api_total)

    notes: list[str] = []
    if retries >= MAX_BROADEN_RETRIES and len(relevant) < min_postings:
        if len(relevant) == 0:
            notes.append(
                f"No relevant postings found after {retries} search broadening attempt(s)."
            )
        else:
            notes.append(
                f"Limited data: only {len(relevant)} relevant posting(s) found after {retries} broadening attempt(s) (target >= {min_postings})."
            )

    result: dict[str, Any] = {
        "postings": relevant,
        "api_total_count": api_total_count,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
    }
    if new_errors:
        result["fetch_errors"] = new_errors
    if notes:
        result["run_notes"] = notes
    return result


def route_after_collect(
    state: ScoutState,
    *,
    min_postings: int = MIN_POSTINGS,
) -> Literal["broaden_search", "dispatch_batches", "finalize"]:
    """Route to analysis when enough postings exist or retries hit max; safe-exit on 0."""
    postings = state.get("postings") or []
    retries = int(state.get("retries", 0))

    if len(postings) >= min_postings:
        return "dispatch_batches"
    if retries >= MAX_BROADEN_RETRIES:
        if len(postings) == 0:
            return "finalize"
        return "dispatch_batches"
    return "broaden_search"


def _expand_title_synonyms(variants: list[str]) -> list[str]:
    existing_lower = {v.lower() for v in variants}
    added: list[str] = []

    for variant in variants:
        key = variant.lower().strip()
        for syn in _SYNONYM_EXPANSIONS.get(key, []):
            if syn.lower() not in existing_lower:
                added.append(syn)
                existing_lower.add(syn.lower())

    # Generic fallback: strip leading seniority modifiers or drop final qualifier word.
    if not added:
        for variant in variants:
            words = variant.split()
            stripped = [w for w in words if w.lower() not in _MODIFIER_WORDS]
            if stripped and len(stripped) < len(words):
                cand = " ".join(stripped)
                if cand.lower() not in existing_lower:
                    added.append(cand)
                    existing_lower.add(cand.lower())
            elif len(words) >= 3:
                cand = " ".join(words[-2:])
                if cand.lower() not in existing_lower:
                    added.append(cand)
                    existing_lower.add(cand.lower())

    return added[:3]


def _next_days_old(current: int) -> int | None:
    for step in MAX_DAYS_OLD_LADDER:
        if step > current:
            return step
    return None


def _widen_location(where: str, request: HiringRequest | None) -> tuple[str, str] | None:
    current = where.strip()
    if not current:
        return None

    lower = current.lower()
    if lower in _CITY_TO_REGION:
        region = _CITY_TO_REGION[lower]
        if region.lower() != lower:
            return region, f"widened location from '{current}' to '{region}'"

    # Check if request.location gives a multi-part place like "Pune, Maharashtra, India"
    if request and request.location:
        parts = [p.strip() for p in request.location.split(",") if p.strip()]
        if len(parts) >= 3 and parts[0].lower() == lower:
            return parts[1], f"widened location from '{current}' to '{parts[1]}'"

    return "", f"widened location from '{current}' to whole country"


def broaden_search(state: ScoutState) -> dict[str, Any]:
    """Relax one search dimension at a time (synonyms -> recency -> geography) and log it."""
    plan = state["plan"]
    request = state.get("request")
    if isinstance(request, dict):
        request = HiringRequest.model_validate(request)
    retries = int(state.get("retries", 0)) + 1

    new_variants = list(plan.title_variants)
    new_days = plan.max_days_old
    new_where = plan.where
    change_desc = ""

    # Step 1 (retry 1): add broader title synonyms if available; else extend lookback window.
    # Step 2 (retry 2): widen geography (city -> region -> country) if scoped; else extend lookback.
    if retries == 1:
        extra_syns = _expand_title_synonyms(new_variants)
        if extra_syns:
            new_variants.extend(extra_syns)
            change_desc = f"added title synonyms {extra_syns}"
        else:
            next_days = _next_days_old(new_days)
            if next_days is not None:
                change_desc = f"extended max_days_old from {new_days} to {next_days}"
                new_days = next_days
            else:
                widened = _widen_location(new_where, request)
                if widened is not None:
                    new_where, change_desc = widened
    else:
        widened = _widen_location(new_where, request)
        if widened is not None:
            new_where, change_desc = widened
        else:
            next_days = _next_days_old(new_days)
            if next_days is not None:
                change_desc = f"extended max_days_old from {new_days} to {next_days}"
                new_days = next_days
            else:
                extra_syns = _expand_title_synonyms(new_variants)
                if extra_syns:
                    new_variants.extend(extra_syns)
                    change_desc = f"added title synonyms {extra_syns}"

    if not change_desc:
        change_desc = "retried search with current broadened parameters"

    updated_plan = SearchPlan(
        title_variants=new_variants,
        country_code=plan.country_code,
        where=new_where,
        max_days_old=new_days,
        target_n=plan.target_n,
        exclude_terms=plan.exclude_terms,
    )

    return {
        "plan": updated_plan,
        "retries": retries,
        "run_notes": [f"Broaden #{retries}: {change_desc}."],
    }
