"""Intake node: normalizes free-text or form hiring inputs into a HiringRequest."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scout.llm import invoke_structured
from scout.schemas import HiringRequest, ScoutState

_INTAKE_SYSTEM_PROMPT = """You parse a hiring market research request into a structured HiringRequest.
Extract only what is explicitly stated:
- role: the requested job title or role phrase (keep vague terms like "Engineer" verbatim; do not guess specialization).
- location: the requested city, state/region, or country (keep verbatim; empty string if omitted).
- seniority: explicit seniority level (e.g. "senior", "mid-level", "junior", "intern", "lead"), or null if not stated.
- remote: "remote", "onsite", or "hybrid" if explicitly stated, else null.
- currency: 3-letter ISO currency code if explicitly stated (e.g. "INR", "USD", "EUR", "GBP"), else null.
- budget: explicit compensation budget or salary range if stated (e.g. "18-24 LPA", "$130k-$160k"), else null.
- company_context: explicit description of the hiring company/team if stated (e.g. "Series A fintech startup", "enterprise healthcare company"), else null.
- raw_text: preserve the original request text.
If the input is empty or unintelligible, return empty strings for role and location."""


def _coerce_request(raw_req: Any) -> HiringRequest:
    if isinstance(raw_req, HiringRequest):
        return raw_req
    if isinstance(raw_req, dict):
        return HiringRequest.model_validate(raw_req)
    if isinstance(raw_req, str):
        return HiringRequest(raw_text=raw_req)
    return HiringRequest()


def intake(state: ScoutState, *, llm: Any | None = None) -> dict[str, Any]:
    """Parse raw_text and/or structured form fields into a normalized HiringRequest."""
    req = _coerce_request(state.get("request"))
    raw_text = req.raw_text.strip()

    # Fast path: no raw_text to parse, or all mandatory + optional fields are already populated.
    if not raw_text:
        return {"request": req}

    # In production (llm is None), pass normalized raw_text straight to assess_clarity,
    # which extracts and validates all 7 slots in a single LLM round-trip.
    if llm is None:
        return {"request": req}

    if (
        req.role
        and req.location
        and req.seniority
        and req.remote
        and req.currency
        and req.budget
        and req.company_context
    ):
        return {"request": req}

    notes: list[str] = []
    try:
        parsed = invoke_structured(
            HiringRequest,
            [
                SystemMessage(content=_INTAKE_SYSTEM_PROMPT),
                HumanMessage(content=f"Parse this hiring request:\n{raw_text}"),
            ],
            llm=llm,
        )
        merged = HiringRequest(
            role=req.role or parsed.role,
            location=req.location or parsed.location,
            seniority=req.seniority or parsed.seniority,
            remote=req.remote or parsed.remote,
            currency=req.currency or parsed.currency,
            budget=req.budget or parsed.budget,
            company_context=req.company_context or parsed.company_context,
            raw_text=raw_text,
        )
    except Exception as exc:
        merged = req
        notes.append(f"Intake LLM parsing degraded ({exc}); proceeding with raw input.")

    result: dict[str, Any] = {"request": merged}
    if notes:
        result["run_notes"] = notes
    return result
