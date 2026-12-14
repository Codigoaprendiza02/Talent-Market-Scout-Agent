"""LangGraph StateGraph construction for Talent Market Scout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore

from scout.config import MIN_POSTINGS
from scout.nodes.analyse import (
    analyse_batch,
    dispatch_batches,
    fan_out_batches,
    merge_analysis,
)
from scout.nodes.brief import finalize, write_brief
from scout.nodes.clarify import assess_clarity, clarify, route_after_clarity
from scout.nodes.fetch import (
    broaden_search,
    collect,
    fetch_agent,
    route_after_collect,
    route_after_fetch,
)
from scout.nodes.intake import intake
from scout.nodes.plan import approve_plan, plan_search
from scout.schemas import ScoutState
from scout.tools.adzuna import search_jobs

_ALLOWED_SCHEMA_TYPES = [
    ("scout.schemas", name)
    for name in (
        "HiringRequest",
        "SlotState",
        "ClarityQuestion",
        "ClarityAssessment",
        "QA",
        "SearchPlan",
        "Posting",
        "PostingSkills",
        "BatchResult",
        "EmployerCount",
        "DemandStats",
        "CompStats",
        "SkillStat",
        "OutlookSignals",
        "MarketStats",
        "Insight",
        "SalaryBand",
        "Recommendations",
        "HiringOutlook",
        "RunNotesSummary",
        "CompetitorPick",
        "CompetitorMatch",
        "BriefDraft",
        "MarketBrief",
    )
]


def create_memory_checkpointer() -> MemorySaver:
    """Create a MemorySaver with allowlisted scout.schemas types for clean msgpack serde."""
    return MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_SCHEMA_TYPES)
    )


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    *,
    intake_llm: Any | None = None,
    clarity_llm: Any | None = None,
    plan_llm: Any | None = None,
    fetch_llm: Any | None = None,
    analyse_llm: Any | None = None,
    analyse_fallback_llm: Any | None = None,
    canonical_llm: Any | None = None,
    brief_llm: Any | None = None,
    brief_fallback_llm: Any | None = None,
    output_dir: Path | None = None,
    enable_plan_approval: bool | None = None,
    min_postings: int = MIN_POSTINGS,
):
    """Build and compile the Talent Market Scout StateGraph (complete pipeline)."""
    saver = checkpointer if checkpointer is not None else create_memory_checkpointer()

    def _intake_node(state: ScoutState) -> dict[str, Any]:
        return intake(state, llm=intake_llm)

    def _assess_clarity_node(state: ScoutState) -> dict[str, Any]:
        return assess_clarity(state, llm=clarity_llm)

    def _plan_search_node(state: ScoutState) -> dict[str, Any]:
        return plan_search(state, llm=plan_llm)

    def _approve_plan_node(state: ScoutState) -> dict[str, Any]:
        return approve_plan(state, enable_approval=enable_plan_approval)

    def _fetch_agent_node(state: ScoutState) -> dict[str, Any]:
        return fetch_agent(state, llm=fetch_llm)

    def _collect_node(state: ScoutState) -> dict[str, Any]:
        return collect(state, min_postings=min_postings)

    def _route_after_collect(state: ScoutState) -> str:
        return route_after_collect(state, min_postings=min_postings)

    def _analyse_batch_node(batch_state: dict[str, Any]) -> dict[str, Any]:
        return analyse_batch(
            batch_state,
            llm=analyse_llm,
            fallback_llm=analyse_fallback_llm,
        )

    def _merge_analysis_node(state: ScoutState) -> dict[str, Any]:
        return merge_analysis(
            state,
            llm=canonical_llm,
            fallback_llm=analyse_fallback_llm,
        )

    def _write_brief_node(state: ScoutState) -> dict[str, Any]:
        return write_brief(
            state,
            llm=brief_llm,
            fallback_llm=brief_fallback_llm,
        )

    def _finalize_node(state: ScoutState) -> dict[str, Any]:
        return finalize(state, output_dir=output_dir)

    builder = StateGraph(ScoutState)
    builder.add_node("intake", _intake_node)
    builder.add_node("assess_clarity", _assess_clarity_node)
    builder.add_node("clarify", clarify)
    builder.add_node("plan_search", _plan_search_node)
    builder.add_node("approve_plan", _approve_plan_node)
    builder.add_node("fetch_agent", _fetch_agent_node)
    builder.add_node("tools", ToolNode([search_jobs]))
    builder.add_node("collect", _collect_node)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("dispatch_batches", dispatch_batches)
    builder.add_node("analyse_batch", _analyse_batch_node)
    builder.add_node("merge_analysis", _merge_analysis_node)
    builder.add_node("write_brief", _write_brief_node)
    builder.add_node("finalize", _finalize_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {
            "plan_search": "plan_search",
            "clarify": "clarify",
            "finalize": "finalize",
        },
    )
    builder.add_edge("clarify", "assess_clarity")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_agent")
    builder.add_conditional_edges(
        "fetch_agent",
        route_after_fetch,
        {
            "tools": "tools",
            "collect": "collect",
        },
    )
    builder.add_edge("tools", "fetch_agent")
    builder.add_conditional_edges(
        "collect",
        _route_after_collect,
        {
            "broaden_search": "broaden_search",
            "dispatch_batches": "dispatch_batches",
            "finalize": "finalize",
        },
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_conditional_edges(
        "dispatch_batches",
        fan_out_batches,
        ["analyse_batch", "merge_analysis"],
    )
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "write_brief")
    builder.add_edge("write_brief", "finalize")
    builder.add_edge("finalize", END)

    compile_kwargs: dict[str, Any] = {"checkpointer": saver}
    if store is not None:
        compile_kwargs["store"] = store
    return builder.compile(**compile_kwargs)
