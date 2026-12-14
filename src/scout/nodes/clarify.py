"""Slot-based clarity assessment, HITL interrupt/resume node, and clarity router."""

from __future__ import annotations

from collections import Counter
import json
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from scout.config import (
    ASK_REGION_SCOPE,
    MAX_ASKS_PER_SLOT,
    MAX_QUESTIONS_PER_ROUND,
    SAFETY_MAX_ROUNDS,
)
from scout.llm import invoke_structured
from scout.schemas import (
    ClarityAssessment,
    ClarityQuestion,
    HiringRequest,
    QA,
    RemoteMode,
    ScoutState,
    SlotAssessmentOutput,
    SlotName,
    SlotState,
)

# Mandatory slots must all be resolved before starting search.
_MANDATORY_SLOTS: tuple[SlotName, ...] = (
    "role",
    "location",
    "seniority",
    "remote",
    "currency",
)
# Optional personalization slots: asked alongside missing mandatory slots (never block search).
_OPTIONAL_SLOTS: tuple[SlotName, ...] = ("budget", "company_context")
_ALL_SLOTS: tuple[SlotName, ...] = _MANDATORY_SLOTS + _OPTIONAL_SLOTS
_VALID_REMOTE_MODES: set[str] = {"remote", "onsite", "hybrid"}

_UMBRELLA_SUBROLES: dict[str, list[str]] = {
    "engineer": [
        "Software Engineer",
        "Systems Engineer",
        "Civil Engineer",
        "Mechanical Engineer",
        "Electrical Engineer",
    ],
    "developer": [
        "Backend Developer",
        "Frontend Developer",
        "Full Stack Developer",
        "Mobile Developer",
    ],
    "analyst": [
        "Data Analyst",
        "Business Analyst",
        "Financial Analyst",
        "Security Analyst",
    ],
    "manager": [
        "Product Manager",
        "Project Manager",
        "Engineering Manager",
        "Program Manager",
    ],
    "pm": [
        "Product Manager",
        "Project Manager",
        "Program Manager",
    ],
    "designer": [
        "UI/UX Designer",
        "Product Designer",
        "Graphic Designer",
    ],
    "consultant": [
        "Management Consultant",
        "IT / Technology Consultant",
        "SAP / ERP Consultant",
    ],
    "architect": [
        "Solutions Architect",
        "Cloud Architect",
        "Data Architect",
        "Enterprise Architect",
    ],
    "scientist": [
        "Data Scientist",
        "Machine Learning Scientist",
        "Research Scientist",
    ],
}

_SENIORITY_PREFIXES: set[str] = {
    "intern",
    "entry",
    "entry-level",
    "junior",
    "jr",
    "jr.",
    "mid",
    "mid-level",
    "senior",
    "sr",
    "sr.",
    "lead",
    "staff",
    "principal",
    "associate",
    "trainee",
}

_DEFAULT_OPTIONS: dict[SlotName, list[str]] = {
    "role": [
        "Software Engineer",
        "Data Analyst",
        "Product Manager",
        "Data Scientist",
    ],
    "location": [
        "Bangalore, India",
        "Austin, TX, USA",
        "London, UK",
        "United States",
    ],
    "seniority": [
        "Entry-level / Junior",
        "Mid-level",
        "Senior",
        "Lead / Principal",
    ],
    "remote": [
        "Remote",
        "Hybrid",
        "Onsite",
    ],
    "currency": [
        "USD",
        "INR",
        "GBP",
        "EUR",
    ],
    "budget": [
        "Market median (benchmark only)",
        "Competitive (P50-P75)",
    ],
    "company_context": [
        "Early-stage startup",
        "Growth-stage / Scale-up",
        "Enterprise / Established",
    ],
}

_CLARITY_SYSTEM_PROMPT = """You evaluate whether a hiring market request contains all required details before searching Adzuna jobs.
Read BOTH `request.raw_text` and any structured fields on `request`, plus `qa_log`, and return a SlotAssessmentOutput containing a SlotState for EVERY one of these 7 slots:

MANDATORY SLOTS (blocking=true):
1. role (blocking=true): resolved when it names one specific profession/subrole (e.g. "Data Analyst", "Software Engineer", "Civil Engineer", "Systems Engineer").
   - IMPORTANT: Broad umbrella roles that have multiple distinct subroles MUST be marked status="ambiguous" with 4-5 concrete subroles in `candidates`, including:
     * "Engineer" -> ["Software Engineer", "Systems Engineer", "Civil Engineer", "Mechanical Engineer", "Electrical Engineer"]
     * "Developer" -> ["Backend Developer", "Frontend Developer", "Full Stack Developer", "Mobile Developer"]
     * "Analyst" (without domain) -> ["Data Analyst", "Business Analyst", "Financial Analyst", "Security Analyst"]
     * "Manager" / "PM" -> ["Product Manager", "Project Manager", "Engineering Manager", "Program Manager"]
     * "Designer" -> ["UI/UX Designer", "Product Designer", "Graphic Designer"]
     * "Consultant" -> ["Management Consultant", "IT / Technology Consultant", "SAP / ERP Consultant"]
     * "Architect" -> ["Solutions Architect", "Cloud Architect", "Data Architect", "Enterprise Architect"]
     * "Scientist" -> ["Data Scientist", "Machine Learning Scientist", "Research Scientist"]
   - Empty/garbage -> status="missing".
   - CRITICAL: Whenever role is resolved (e.g. request had "Engineer" and user answered "systems"), set `value` to the FULL resolved subrole title (e.g. "Systems Engineer"), NEVER leave `value` null or keep the unclarified umbrella word.
2. location (blocking=true): resolved when it maps to one searchable place (city, state/region, or country) and unambiguous country.
   - Use world knowledge before asking: "Bangalore" -> India (resolved: "Bangalore, India"); "Austin" -> Texas, USA (resolved: "Austin, TX, USA").
   - Region/state scope rule: {region_rule}
   - Multi-place names ("Springfield", "Georgia") or non-English / uncertain / unknown place names (e.g. "Munchen", "Colonia") are ambiguous -> mark status="ambiguous" and list plausible normalized candidates with country (e.g. ["Munich, Germany", "Other"]).
   - Empty/garbage -> missing.
   - CRITICAL: Whenever location is resolved, set `value` to the normalized place string (e.g. "Texas, USA", "Bangalore, India", "Munich, Germany"), NEVER null.
3. seniority (blocking=true): resolved ONLY if explicitly stated in request or qa_log (e.g. "Intern", "Entry-level / Junior", "Mid-level", "Senior", "Lead / Principal"). If not yet stated, mark status="missing" with value=null and candidates=["Entry-level / Junior", "Mid-level", "Senior", "Lead / Principal"]. Contradictory terms ("senior intern") -> status="ambiguous".
4. remote (blocking=true): resolved ONLY if explicitly stated/volunteered as "remote", "onsite", or "hybrid" (set value to lowercase "remote", "onsite", or "hybrid"). If not yet stated, mark status="missing" with value=null and candidates=["Remote", "Hybrid", "Onsite"].
5. currency (blocking=true): resolved ONLY if explicitly stated/volunteered as a 3-letter ISO code (e.g. "INR", "USD", "GBP", "EUR") or unambiguous currency name ("rupees" -> "INR", "dollars" -> "USD"). If not yet stated, mark status="missing" with value=null and candidates prioritizing the local currency for location if known.

OPTIONAL PERSONALIZATION SLOTS (blocking=false):
6. budget (blocking=false): resolved if a hiring budget or compensation range is explicitly stated in request or qa_log (e.g. "18-24 LPA", "$130k-$160k"). Otherwise status="missing" with value=null. If skipped / "no preference" / "market median" -> status="no_preference", value=null.
7. company_context (blocking=false): resolved if company stage, industry, or team context is explicitly stated (e.g. "Series B fintech startup", "Enterprise healthcare"). Otherwise status="missing" with value=null. If skipped / "no preference" -> status="no_preference", value=null.

Interpretation rules for Q&A history:
- Re-derive ALL 7 slots from the original request PLUS the full qa_log.
- One reply can resolve multiple slots (e.g. "software, Austin, senior, remote, USD" resolves all named slots at once).
- "no preference", "any", "anywhere", "doesn't matter", "skip", "local" (for currency) on a slot -> status="no_preference", with value=null (or broadest reading for role/location).
- If the user answered only a subset of the asked questions, resolve the answered slot(s) and keep unanswered ones status="missing".
- Vague partial answers (e.g. "tech stuff") -> keep status="ambiguous" and provide NARROWER candidates reflecting that hint.
- Off-topic or unparseable answers (e.g. "idk", "pizza", "asdf") -> keep status="ambiguous" or "missing" without fabricating resolution."""


def _build_clarity_messages(
    request: HiringRequest,
    qa_log: list[QA],
) -> list[SystemMessage | HumanMessage]:
    region_rule = (
        "ASK_REGION_SCOPE is ON: state/region-only locations (e.g. 'Texas', 'Karnataka') are ambiguous between searching the whole state vs. a major city; list 3-4 major cities plus the whole state as candidates."
        if ASK_REGION_SCOPE
        else "ASK_REGION_SCOPE is OFF: state/region-level locations (e.g. 'Texas', 'Karnataka') count as RESOLVED at whole-state/region scope, and note the region scope in ambiguity_reasons (e.g. 'Texas read as the whole state')."
    )
    payload = {
        "request": request.model_dump(),
        "qa_log": [qa.model_dump() for qa in qa_log],
    }
    return [
        SystemMessage(content=_CLARITY_SYSTEM_PROMPT.format(region_rule=region_rule)),
        HumanMessage(content=json.dumps(payload, separators=(",", ":"))),
    ]


def _match_umbrella_role(value: str | None) -> tuple[str, list[str]] | None:
    """Return (canonical umbrella word, subroles) if value is a bare umbrella role."""
    if not value:
        return None
    words = [w.strip(".,;:!?()[]{}") for w in value.lower().split()]
    core_words = [w for w in words if w and w not in _SENIORITY_PREFIXES]
    if len(core_words) == 1 and core_words[0] in _UMBRELLA_SUBROLES:
        base = core_words[0]
        return base.capitalize(), list(_UMBRELLA_SUBROLES[base])
    return None


def _normalize_slots(
    raw_slots: list[SlotState],
    request: HiringRequest,
    qa_log: list[QA] | None = None,
) -> dict[SlotName, SlotState]:
    by_name: dict[SlotName, SlotState] = {}
    role_no_pref = any(
        qa.slot == "role"
        and any(tok in qa.answer.lower() for tok in ("no preference", "any", "doesn't matter"))
        for qa in (qa_log or [])
    )
    for slot in raw_slots:
        is_blocking = slot.name in _MANDATORY_SLOTS
        val = slot.value
        status = slot.status
        cands = [c.strip() for c in slot.candidates if c and c.strip()]
        if status == "resolved" and (not val or val.lower() in {"any", "none", "null", "n/a", "skip"}):
            req_val = getattr(request, slot.name, None)
            if req_val:
                val = str(req_val)
            else:
                val = None
                status = "missing"
        if slot.name == "role" and not role_no_pref:
            umbrella = _match_umbrella_role(val or request.role)
            if status == "resolved" and umbrella is not None:
                status = "ambiguous"
                val = None
                if not cands:
                    cands = umbrella[1]
            elif status == "ambiguous" and not cands and umbrella is not None:
                cands = umbrella[1]
        if slot.name == "remote" and status == "resolved" and val:
            norm_remote = val.strip().lower()
            if norm_remote in _VALID_REMOTE_MODES:
                val = norm_remote
            else:
                status = "ambiguous"
                val = None
        if slot.name == "currency" and status == "resolved" and val:
            val = val.strip().upper()

        by_name[slot.name] = SlotState(
            name=slot.name,
            value=val,
            status=status,
            candidates=cands,
            blocking=is_blocking,
        )

    for name in _ALL_SLOTS:
        if name not in by_name:
            req_val = getattr(request, name, None)
            status = "resolved" if req_val else "missing"
            by_name[name] = SlotState(
                name=name,
                value=str(req_val) if req_val else None,
                status=status,
                candidates=list(_DEFAULT_OPTIONS[name]),
                blocking=name in _MANDATORY_SLOTS,
            )
    return by_name


def _append_unique_note(
    existing_notes: list[str],
    new_notes: list[str],
    note: str,
) -> None:
    if note and note not in existing_notes and note not in new_notes:
        new_notes.append(note)


def _fallback_default_value(slot_name: SlotName, slot: SlotState, request: HiringRequest) -> str | None:
    if slot_name in ("seniority", "remote", "currency", "budget", "company_context"):
        req_val = getattr(request, slot_name, None)
        return str(req_val) if req_val else None
    if slot.candidates:
        return slot.candidates[0]
    req_val = getattr(request, slot_name, None)
    if req_val:
        return str(req_val)
    if slot_name == "role":
        return "Software Engineer"
    return "United States"


def _build_question_for_slot(
    slot_name: SlotName,
    slot: SlotState,
    qa_log: list[QA],
    round_num: int,
    request: HiringRequest | None = None,
) -> ClarityQuestion:
    prior_qas = [qa for qa in qa_log if qa.slot == slot_name]
    asked_texts = {qa.question for qa in prior_qas}

    options = slot.candidates[:5] or list(_DEFAULT_OPTIONS[slot_name])

    role_label = request.role.strip() if request and request.role else ""
    if not role_label and slot_name == "role" and request and request.raw_text:
        for base in _UMBRELLA_SUBROLES:
            if base in request.raw_text.lower().split():
                role_label = base.capitalize()
                break
    ambiguous_role_prompt = (
        f"'{role_label}' has multiple subroles — which specific subrole should we search?"
        if role_label
        else "Which specific role focus or subrole should we search?"
    )

    first_round_prompts: dict[tuple[SlotName, str], str] = {
        ("role", "missing"): "Which job role or subrole would you like to scout?",
        ("role", "ambiguous"): ambiguous_role_prompt,
        ("location", "missing"): "Which city, state/region, or country should we search?",
        ("location", "ambiguous"): "Which specific location should we search?",
        ("seniority", "missing"): "What seniority level are you targeting?",
        ("seniority", "ambiguous"): "Which specific seniority level fits this role?",
        ("remote", "missing"): "What work mode should we focus on (remote, hybrid, or onsite)?",
        ("remote", "ambiguous"): "Which work arrangement should we search?",
        ("currency", "missing"): "Which currency should compensation stats be reported in?",
        ("currency", "ambiguous"): "Which reporting currency should we use?",
        ("budget", "missing"): "(Optional) What is your target compensation budget or salary range?",
        ("company_context", "missing"): "(Optional) Tell us briefly about the company/team for personalized advice:",
    }

    if not prior_qas:
        text = first_round_prompts.get(
            (slot_name, slot.status),
            f"Please specify {slot_name} for this market search.",
        )
    else:
        last_answer = prior_qas[-1].answer.strip() or "your previous reply"
        text = (
            f"To clarify '{last_answer}' for {slot_name} (round {round_num}), "
            "which option should we use?"
        )

    if text in asked_texts:
        text = f"{text} (clarification round {round_num})"

    return ClarityQuestion(slot=slot_name, text=text, options=options)


def _fallback_slot_assessment(request: HiringRequest) -> SlotAssessmentOutput:
    """Deterministic slot assessment fallback if the clarity LLM fails completely."""
    slots = [
        SlotState(
            name=name,
            value=getattr(request, name) or None,
            status="resolved" if getattr(request, name) else "missing",
            candidates=list(_DEFAULT_OPTIONS[name]),
            blocking=name in _MANDATORY_SLOTS,
        )
        for name in _ALL_SLOTS
    ]
    return SlotAssessmentOutput(slots=slots, ambiguity_reasons=[])


def assess_clarity(state: ScoutState, *, llm: Any | None = None) -> dict[str, Any]:
    """Evaluate mandatory and optional slots; ask missing details only when mandatory slots need clarity."""
    request = state.get("request") or HiringRequest()
    if isinstance(request, dict):
        request = HiringRequest.model_validate(request)
    qa_log = list(state.get("qa_log") or [])
    clarify_rounds = int(state.get("clarify_rounds", 0))
    existing_notes = list(state.get("run_notes") or [])
    new_notes: list[str] = []

    try:
        llm_out = invoke_structured(
            SlotAssessmentOutput,
            _build_clarity_messages(request, qa_log),
            llm=llm,
        )
    except Exception as exc:
        _append_unique_note(
            existing_notes,
            new_notes,
            f"Clarity LLM failed ({exc}); using deterministic slot assessment fallback.",
        )
        llm_out = _fallback_slot_assessment(request)

    slots = _normalize_slots(llm_out.slots, request, qa_log=qa_log)
    asks_per_slot = Counter(qa.slot for qa in qa_log)

    # Apply stop rules and assumption logging across mandatory slots.
    for name in _MANDATORY_SLOTS:
        slot = slots[name]
        if slot.status == "no_preference":
            if name == "role" and not slot.value:
                slot.value = request.role or "General Role"
            elif name == "location" and not slot.value:
                slot.value = request.location or "Whole country"
            elif name in ("seniority", "remote", "currency"):
                slot.value = None
            desc = slot.value if slot.value else ("any" if name != "currency" else "local country default")
            _append_unique_note(
                existing_notes,
                new_notes,
                f"Assumption ({name}): user indicated no preference; using '{desc}'.",
            )
        elif slot.status in ("ambiguous", "missing"):
            if asks_per_slot[name] >= MAX_ASKS_PER_SLOT or clarify_rounds >= SAFETY_MAX_ROUNDS:
                default_val = _fallback_default_value(name, slot, request)
                slot.status = "defaulted"
                slot.value = default_val
                desc = default_val if default_val else ("any" if name != "currency" else "local country default")
                _append_unique_note(
                    existing_notes,
                    new_notes,
                    f"Assumption ({name}): defaulted to '{desc}' after {asks_per_slot[name]} unresolved attempt(s).",
                )

    # Mark optional slots asked once and left unanswered as defaulted so they never block or re-ask.
    for opt_name in _OPTIONAL_SLOTS:
        opt_slot = slots[opt_name]
        if opt_slot.status == "no_preference":
            opt_slot.value = None
        elif opt_slot.status != "resolved" and asks_per_slot[opt_name] >= 1:
            opt_slot.status = "defaulted"
            opt_slot.value = None

    # Short-circuit unrecoverable empty/garbage requests as soon as both role and location default.
    if (
        not request.role
        and not request.location
        and slots["role"].status == "defaulted"
        and slots["location"].status == "defaulted"
    ):
        _append_unique_note(
            existing_notes,
            new_notes,
            "Unrecoverable input: no valid job role or location provided after clarification.",
        )
        clarity = ClarityAssessment(
            is_clear=True,
            questions=[],
            ambiguity_reasons=["Unrecoverable empty or unrecognized hiring request."],
        )
        result: dict[str, Any] = {
            "slots": slots,
            "clarity": clarity,
            "request": HiringRequest(role="", location="", raw_text=request.raw_text),
        }
        if new_notes:
            result["run_notes"] = new_notes
        return result

    unresolved_mandatory = [
        name for name in _MANDATORY_SLOTS if slots[name].status in ("ambiguous", "missing")
    ]

    if not unresolved_mandatory:
        for reason in llm_out.ambiguity_reasons:
            if "state" in reason.lower() or "region" in reason.lower():
                _append_unique_note(existing_notes, new_notes, f"Assumption (location): {reason}")

        remote_val = slots["remote"].value
        normalized_remote: RemoteMode | None = None
        if slots["remote"].status == "resolved" and remote_val:
            cand = remote_val.strip().lower()
            if cand in _VALID_REMOTE_MODES:
                normalized_remote = cand  # type: ignore[assignment]

        resolved_budget = (
            slots["budget"].value
            if slots["budget"].status == "resolved"
            else request.budget
        )
        resolved_company = (
            slots["company_context"].value
            if slots["company_context"].status == "resolved"
            else request.company_context
        )

        resolved_request = HiringRequest(
            role=slots["role"].value or request.role,
            location=slots["location"].value or request.location,
            seniority=(
                slots["seniority"].value
                if slots["seniority"].status == "resolved"
                else None
            ),
            remote=normalized_remote,
            currency=(
                slots["currency"].value.upper()
                if slots["currency"].status == "resolved" and slots["currency"].value
                else None
            ),
            budget=resolved_budget,
            company_context=resolved_company,
            raw_text=request.raw_text,
        )

        clarity = ClarityAssessment(
            is_clear=True,
            questions=[],
            ambiguity_reasons=llm_out.ambiguity_reasons,
        )
        result = {
            "slots": slots,
            "clarity": clarity,
            "request": resolved_request,
        }
        if new_notes:
            result["run_notes"] = new_notes
        return result

    # Unresolved mandatory slots remain: batch up to MAX_QUESTIONS_PER_ROUND (3) into one pause,
    # filling any spare room with unasked optional personalization questions (budget, company_context).
    next_round = clarify_rounds + 1
    slots_to_ask: list[SlotName] = list(unresolved_mandatory[:MAX_QUESTIONS_PER_ROUND])
    if len(slots_to_ask) < MAX_QUESTIONS_PER_ROUND:
        for opt_name in _OPTIONAL_SLOTS:
            if len(slots_to_ask) >= MAX_QUESTIONS_PER_ROUND:
                break
            if (
                slots[opt_name].status == "missing"
                and asks_per_slot[opt_name] == 0
            ):
                slots_to_ask.append(opt_name)

    questions = [
        _build_question_for_slot(name, slots[name], qa_log, next_round, request=request)
        for name in slots_to_ask
    ]
    clarity = ClarityAssessment(
        is_clear=False,
        questions=questions,
        ambiguity_reasons=llm_out.ambiguity_reasons,
    )
    result = {"slots": slots, "clarity": clarity}
    if new_notes:
        result["run_notes"] = new_notes
    return result


def clarify(state: ScoutState) -> dict[str, Any]:
    """Pause the graph via interrupt() and record the resumed user answers in qa_log."""
    clarity = state["clarity"]
    round_num = int(state.get("clarify_rounds", 0)) + 1

    # No side effects before interrupt() because LangGraph re-runs this node on resume.
    raw_answers = interrupt(
        {
            "round": round_num,
            "questions": [q.model_dump() for q in clarity.questions],
        }
    )

    new_qas: list[QA] = []
    if isinstance(raw_answers, dict):
        for idx, q in enumerate(clarity.questions):
            ans = raw_answers.get(q.slot, raw_answers.get(str(idx), ""))
            new_qas.append(
                QA(slot=q.slot, question=q.text, answer=str(ans).strip(), round=round_num)
            )
    elif isinstance(raw_answers, (list, tuple)):
        for idx, q in enumerate(clarity.questions):
            ans = raw_answers[idx] if idx < len(raw_answers) else ""
            new_qas.append(
                QA(slot=q.slot, question=q.text, answer=str(ans).strip(), round=round_num)
            )
    else:
        single = "" if raw_answers is None else str(raw_answers).strip()
        for q in clarity.questions:
            new_qas.append(
                QA(slot=q.slot, question=q.text, answer=single, round=round_num)
            )

    return {
        "qa_log": new_qas,
        "clarify_rounds": round_num,
    }


def route_after_clarity(state: ScoutState) -> Literal["plan_search", "clarify", "finalize"]:
    """Conditional edge router: proceed to plan_search when clear, clarify when not, or finalize if unrecoverable."""
    clarity = state["clarity"]
    if not clarity.is_clear:
        return "clarify"
    request = state.get("request")
    if isinstance(request, HiringRequest) and not request.role and not request.location:
        return "finalize"
    if isinstance(request, dict) and not request.get("role") and not request.get("location"):
        return "finalize"
    return "plan_search"
