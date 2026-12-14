"""Parallel MapReduce skill extraction and deterministic MarketStats assembly (Phase 5)."""

from __future__ import annotations

from datetime import datetime
import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout.config import (
    BATCH_SIZE,
    EXTRACTION_MODEL,
    FALLBACK_MODEL,
    SNIPPET_MAX_CHARS,
)
from scout.llm import invoke_structured
from scout.schemas import (
    BatchResult,
    HiringRequest,
    Posting,
    PostingSkills,
    ScoutState,
    SkillCanonicalization,
)
from scout.stats import (
    assemble_market_stats,
    clean_skill_surface,
    collect_long_tail_skills,
)

# Module-level cache for long-tail skill canonicalization across runs/batches.
_CANONICAL_CACHE: dict[str, str] = {}

_EXTRACT_SYSTEM_PROMPT = """You extract explicit technical skills, tools, software, frameworks, languages, and qualifications from job postings.
Rules:
1. Extract ONLY skills explicitly stated in the title or snippet description. Never infer or guess unstated skills.
2. Use short canonical lowercase names (e.g. "python", "sql", "postgresql", "power bi", "excel", "tableau", "aws").
3. Omit soft-skill filler (e.g. "communication", "team player", "problem solving", "hardworking").
4. Return one PostingSkills entry per input posting_id (use empty skills=[] if none are explicitly mentioned)."""

_CANONICAL_SYSTEM_PROMPT = """You normalize long-tail skill strings into clean canonical skill names.
Return SkillCanonicalization.aliases only for strings that are clear synonyms, abbreviations, or punctuation variants of the same skill (e.g. "power-bi desktop" -> "power bi", "ms-excel" -> "excel", "apache spark sql" -> "apache spark").
Keep already-distinct skills unchanged (omit them or map to themselves in lowercase)."""


def clear_canonical_cache() -> None:
    """Clear the in-process skill canonicalization cache (used in unit tests)."""
    _CANONICAL_CACHE.clear()


def dispatch_batches(state: ScoutState) -> dict[str, Any]:
    """Entry node before parallel Send fan-out over posting batches."""
    return {}


def fan_out_batches(state: ScoutState) -> list[Send] | str:
    """Split postings into BATCH_SIZE chunks and emit parallel Send('analyse_batch', ...) tasks."""
    postings = list(state.get("postings") or [])
    if not postings:
        return "merge_analysis"

    sends: list[Send] = []
    for idx, start in enumerate(range(0, len(postings), BATCH_SIZE)):
        chunk = postings[start : start + BATCH_SIZE]
        sends.append(Send("analyse_batch", {"batch": chunk, "batch_index": idx}))
    return sends


def analyse_batch(
    batch_state: dict[str, Any],
    *,
    llm: Any | None = None,
    fallback_llm: Any | None = None,
) -> dict[str, Any]:
    """Extract explicit skills for a single batch of postings with retry + model fallback."""
    raw_batch = list(batch_state.get("batch") or [])
    batch_index = int(batch_state.get("batch_index", 0))
    if not raw_batch:
        return {"batch_results": []}

    postings = [
        item if isinstance(item, Posting) else Posting.model_validate(item)
        for item in raw_batch
    ]
    valid_ids = {p.id for p in postings}
    compact_payload = [
        {
            "posting_id": p.id,
            "title": p.title,
            "description": p.description[:SNIPPET_MAX_CHARS],
        }
        for p in postings
    ]

    try:
        raw_result = invoke_structured(
            BatchResult,
            [
                SystemMessage(content=_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(compact_payload, separators=(",", ":"))),
            ],
            primary_model=EXTRACTION_MODEL,
            fallback_model=FALLBACK_MODEL,
            max_retries=1,
            llm=llm,
            fallback_llm=fallback_llm,
        )
        filtered_items = [
            PostingSkills(posting_id=item.posting_id, skills=item.skills)
            for item in raw_result.items
            if item.posting_id in valid_ids
        ]
        return {"batch_results": [BatchResult(items=filtered_items)]}
    except Exception as exc:
        warning = (
            f"Warning: skipped skill extraction batch {batch_index + 1} "
            f"({len(postings)} postings) after retry and fallback failed ({exc})."
        )
        return {
            "batch_results": [],
            "run_notes": [warning],
        }


def _canonicalize_long_tail(
    long_tail: list[str],
    *,
    llm: Any | None = None,
    fallback_llm: Any | None = None,
) -> tuple[dict[str, str], str | None]:
    uncached = [term for term in long_tail if term not in _CANONICAL_CACHE]
    warning: str | None = None

    if uncached:
        try:
            res = invoke_structured(
                SkillCanonicalization,
                [
                    SystemMessage(content=_CANONICAL_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps({"skills": uncached})),
                ],
                primary_model=EXTRACTION_MODEL,
                fallback_model=FALLBACK_MODEL,
                max_retries=1,
                llm=llm,
                fallback_llm=fallback_llm,
            )
            mapped_lookup = {
                clean_skill_surface(a.raw): clean_skill_surface(a.canonical)
                for a in res.aliases
                if clean_skill_surface(a.raw) and clean_skill_surface(a.canonical)
            }
            for term in uncached:
                _CANONICAL_CACHE[term] = mapped_lookup.get(term, term)
        except Exception as exc:
            warning = (
                f"Skill canonicalization call failed ({exc}); using surface normalization."
            )

    aliases = {
        term: _CANONICAL_CACHE.get(term, term)
        for term in long_tail
    }
    return aliases, warning


def merge_analysis(
    state: ScoutState,
    *,
    llm: Any | None = None,
    fallback_llm: Any | None = None,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Canonicalize long-tail skills, merge batch counts, and compute MarketStats."""
    postings = [
        p if isinstance(p, Posting) else Posting.model_validate(p)
        for p in (state.get("postings") or [])
    ]
    api_total = int(state.get("api_total_count", len(postings)))
    batch_results = [
        br if isinstance(br, BatchResult) else BatchResult.model_validate(br)
        for br in (state.get("batch_results") or [])
    ]
    request = state.get("request") or HiringRequest()
    if isinstance(request, dict):
        request = HiringRequest.model_validate(request)

    long_tail = collect_long_tail_skills(batch_results)
    notes: list[str] = []
    aliases: dict[str, str] = {}
    uncached = [t for t in long_tail if t not in _CANONICAL_CACHE]
    # Skip extra LLM round-trip in production unless there is a sizable unmapped tail (>= 25).
    if long_tail and (llm is not None or len(uncached) >= 25):
        aliases, canon_warning = _canonicalize_long_tail(
            long_tail,
            llm=llm,
            fallback_llm=fallback_llm,
        )
        if canon_warning:
            notes.append(canon_warning)
    elif long_tail:
        aliases = {term: _CANONICAL_CACHE.get(term, term) for term in long_tail}

    stats, covered_count = assemble_market_stats(
        postings,
        api_total,
        batch_results,
        target_currency=request.currency,
        custom_aliases=aliases,
        as_of=as_of,
    )

    if postings and covered_count == 0 and batch_results == []:
        notes.append("Warning: all skill extraction batches failed; skill counts are empty.")

    result: dict[str, Any] = {"stats": stats}
    if notes:
        result["run_notes"] = notes
    return result
