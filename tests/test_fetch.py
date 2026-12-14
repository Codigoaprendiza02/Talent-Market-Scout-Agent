"""Phase 4 tests: plan_search, approve_plan, fetch_agent/ToolNode, collect, broaden loop."""

import json
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
from tenacity import wait_none

from scout.graph import build_graph
from scout.nodes.fetch import broaden_search, is_relevant_posting, route_after_collect
from scout.schemas import (
    BatchResult,
    BriefDraft,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    Insight,
    Posting,
    PostingSkills,
    Recommendations,
    SalaryBand,
    ScoutState,
    SearchPlan,
    SkillCanonicalization,
    SlotAssessmentOutput,
    SlotState,
)
from scout.tools.adzuna import AdzunaClient

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adzuna_data_analyst_bangalore.json"


def _load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _clear_slots(req: HiringRequest) -> SlotAssessmentOutput:
    return SlotAssessmentOutput(
        slots=[
            SlotState(name="role", value=req.role or "Data Analyst", status="resolved", blocking=True),
            SlotState(name="location", value=req.location or "Bangalore, India", status="resolved", blocking=True),
            SlotState(name="seniority", value=req.seniority or "Mid-level", status="resolved", blocking=True),
            SlotState(name="remote", value=req.remote or "hybrid", status="resolved", blocking=True),
            SlotState(name="currency", value=req.currency or "INR", status="resolved", blocking=True),
        ]
    )


class FakePlanningFetchLLM:
    """Fake LLM handling clarity, SearchPlan generation, and tool-calling fetch turns."""

    def __init__(self, plan_override: SearchPlan | None = None) -> None:
        self.plan_override = plan_override
        self.tool_call_history: list[list[dict[str, Any]]] = []

    def __call__(self, messages: list[Any], schema: type[Any] | None = None) -> Any:
        if schema is SlotAssessmentOutput:
            payload = json.loads(str(messages[-1].content))
            req = HiringRequest.model_validate(payload["request"])
            return _clear_slots(req)

        if schema is SearchPlan:
            if self.plan_override is not None:
                return self.plan_override
            req = HiringRequest.model_validate_json(str(messages[-1].content))
            cc = "in" if "india" in req.location.lower() or "bangalore" in req.location.lower() or "pune" in req.location.lower() else "us"
            where = req.location.split(",")[0].strip()
            return SearchPlan(
                title_variants=[req.role or "Data Analyst", "Business Analyst"],
                country_code=cc,
                where=where,
                max_days_old=30,
                target_n=100,
                exclude_terms=["intern", "internship"],
            )

        if schema is SkillCanonicalization:
            return SkillCanonicalization(aliases=[])

        if schema is BatchResult:
            items = json.loads(str(messages[-1].content))
            return BatchResult(
                items=[PostingSkills(posting_id=item["posting_id"], skills=["sql"]) for item in items]
            )

        if schema is BriefDraft:
            payload = json.loads(str(messages[-1].content))
            st = payload["stats"]
            return BriefDraft(
                summary=f"Analysed {st['demand']['n_relevant']} postings.",
                insights=[
                    Insight(
                        statement=f"{st['demand']['n_relevant']} relevant postings found.",
                        dimension="demand",
                        confidence="Medium",
                        n_postings=st["demand"]["n_relevant"],
                    )
                ],
                recommendations=Recommendations(
                    job_title=payload["request"]["role"] or "Data Analyst",
                    salary_band=SalaryBand(
                        min=st["comp"]["p25"],
                        max=st["comp"]["p75"],
                        currency=st["comp"]["currency"],
                        period=st["comp"]["period"],
                        basis="Stats basis",
                    ),
                    top_skills=[s["name"] for s in st["skills"][:3]],
                ),
                outlook=HiringOutlook(
                    rating=st["outlook_signals"]["suggested_rating"],
                    reason="Based on computed demand signals.",
                ),
            )

        # Fetch agent call
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="Fetch round complete.")

        payload = json.loads(str(messages[1].content))
        plan = SearchPlan.model_validate(payload["plan"])
        per_variant = int(payload["per_variant_max_results"])
        calls = [
            {
                "name": "search_jobs",
                "args": {
                    "title": variant,
                    "where": plan.where,
                    "country_code": plan.country_code,
                    "max_days_old": plan.max_days_old,
                    "max_results": per_variant,
                },
                "id": f"call-{idx}-{variant}",
                "type": "tool_call",
            }
            for idx, variant in enumerate(plan.title_variants)
        ]
        self.tool_call_history.append([c["args"] for c in calls])
        return AIMessage(content="", tool_calls=calls)


def _patch_adzuna(monkeypatch, handler) -> None:
    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    orig_init = AdzunaClient.__init__

    def _patched_init(self, app_id=None, app_key=None, **kwargs):
        kwargs["http_client"] = mock_http
        kwargs["retry_wait"] = wait_none()
        orig_init(self, app_id=app_id, app_key=app_key, **kwargs)

    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr("scout.tools.adzuna.AdzunaClient.__init__", _patched_init)


def test_phase4_mermaid_and_route_after_collect():
    fake = FakePlanningFetchLLM()
    graph = build_graph(
        clarity_llm=fake,
        plan_llm=fake,
        fetch_llm=fake,
        analyse_llm=fake,
        canonical_llm=fake,
    )
    mermaid = graph.get_graph().draw_mermaid()
    for node in (
        "plan_search",
        "approve_plan",
        "fetch_agent",
        "tools",
        "collect",
        "broaden_search",
        "dispatch_batches",
        "finalize",
    ):
        assert node in mermaid

    dummy_posting = Posting(
        id="1",
        title="Data Analyst",
        created="2026-12-10T00:00:00Z",
    )
    assert route_after_collect(ScoutState(postings=[dummy_posting] * 100, retries=0)) == "dispatch_batches"
    assert route_after_collect(ScoutState(postings=[dummy_posting] * 99, retries=0)) == "broaden_search"
    assert route_after_collect(ScoutState(postings=[dummy_posting] * 10, retries=2)) == "dispatch_batches"
    assert route_after_collect(ScoutState(postings=[], retries=2)) == "finalize"


def test_relevance_gate_filters_noise_and_excluded_terms():
    plan = SearchPlan(
        title_variants=["Data Analyst", "Business Analyst"],
        country_code="in",
        where="Bangalore",
        exclude_terms=["intern", "internship"],
    )
    keep1 = Posting(id="1", title="Sr. Data Analyst", created="2026-12-10T00:00:00Z")
    keep2 = Posting(id="2", title="Data Specialist III", created="2026-12-10T00:00:00Z")
    drop_noise = Posting(id="3", title="IT Delivery", created="2026-12-10T00:00:00Z")
    drop_noise2 = Posting(id="4", title="Group Lead Takeda", created="2026-12-10T00:00:00Z")
    drop_intern = Posting(id="5", title="Data Analyst Intern", created="2026-12-10T00:00:00Z")

    assert is_relevant_posting(keep1, plan) is True
    assert is_relevant_posting(keep2, plan) is True
    assert is_relevant_posting(drop_noise, plan) is False
    assert is_relevant_posting(drop_noise2, plan) is False
    assert is_relevant_posting(drop_intern, plan) is False


def test_clear_request_collects_relevant_postings_with_zero_broadens(monkeypatch, tmp_path):
    payload = _load_fixture()
    _patch_adzuna(monkeypatch, lambda req: httpx.Response(200, json=payload))

    fake = FakePlanningFetchLLM()
    graph = build_graph(
        clarity_llm=fake,
        plan_llm=fake,
        fetch_llm=fake,
        analyse_llm=fake,
        canonical_llm=fake,
        brief_llm=fake,
        output_dir=tmp_path,
        min_postings=30,
    )
    cfg = {"configurable": {"thread_id": "phase4-clear"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore, India",
        seniority="Mid-level",
        remote="hybrid",
        currency="INR",
    )

    nodes_ran: list[str] = []
    for update in graph.stream({"request": req}, config=cfg, stream_mode="updates"):
        nodes_ran.extend(update.keys())

    assert "broaden_search" not in nodes_ran
    assert "dispatch_batches" in nodes_ran
    state = graph.get_state(cfg).values
    assert state["retries"] == 0
    assert len(state["postings"]) >= 30
    assert state["api_total_count"] == payload["count"]
    assert state["messages"] == []
    assert len(fake.tool_call_history) == 1
    assert [c["title"] for c in fake.tool_call_history[0]] == ["Data Analyst", "Business Analyst"]


def test_thin_market_forces_two_broadens_and_logs_steps(monkeypatch, tmp_path):
    payload = _load_fixture()
    # Return only first 10 items per call so min_postings=500 forces max broadens.
    thin_payload = {"count": 10, "results": payload["results"][:10]}
    _patch_adzuna(monkeypatch, lambda req: httpx.Response(200, json=thin_payload))

    fake = FakePlanningFetchLLM(
        plan_override=SearchPlan(
            title_variants=["Data Analyst"],
            country_code="in",
            where="Pune",
            max_days_old=30,
            target_n=100,
            exclude_terms=["intern"],
        )
    )
    graph = build_graph(
        clarity_llm=fake,
        plan_llm=fake,
        fetch_llm=fake,
        analyse_llm=fake,
        canonical_llm=fake,
        brief_llm=fake,
        output_dir=tmp_path,
        min_postings=500,
    )
    cfg = {"configurable": {"thread_id": "phase4-thin"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Pune, India",
        seniority="Mid-level",
        remote="onsite",
        currency="INR",
    )

    out = graph.invoke({"request": req}, config=cfg)
    assert out["retries"] == 2
    assert len(fake.tool_call_history) == 3  # initial + 2 broadens
    assert out["plan"].where == "Maharashtra"
    assert len(out["plan"].title_variants) > 1
    notes_text = "\n".join(out["run_notes"])
    assert "Broaden #1:" in notes_text
    assert "Broaden #2:" in notes_text
    assert "Maharashtra" in notes_text
    assert "Limited data:" in notes_text


def test_zero_postings_or_api_error_safe_exit_to_finalize(monkeypatch, tmp_path):
    _patch_adzuna(monkeypatch, lambda req: httpx.Response(401, text="invalid key"))

    fake = FakePlanningFetchLLM()
    graph = build_graph(
        clarity_llm=fake,
        plan_llm=fake,
        fetch_llm=fake,
        analyse_llm=fake,
        canonical_llm=fake,
        brief_llm=fake,
        output_dir=tmp_path,
        min_postings=30,
    )
    cfg = {"configurable": {"thread_id": "phase4-err"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore, India",
        seniority="Mid-level",
        remote="hybrid",
        currency="INR",
    )

    nodes_ran: list[str] = []
    for update in graph.stream({"request": req}, config=cfg, stream_mode="updates"):
        nodes_ran.extend(update.keys())

    assert "finalize" in nodes_ran
    assert "dispatch_batches" not in nodes_ran
    final = graph.get_state(cfg).values
    assert final["retries"] == 2
    assert final["postings"] == []
    assert len(final["fetch_errors"]) >= 1
    assert final["brief"].run_notes.postings_analysed == 0
    assert "Could not produce a market brief" in final["brief_markdown"]


def test_approve_plan_pause_and_edit_changes_tool_calls(monkeypatch, tmp_path):
    payload = _load_fixture()
    _patch_adzuna(monkeypatch, lambda req: httpx.Response(200, json=payload))

    fake = FakePlanningFetchLLM()
    graph = build_graph(
        clarity_llm=fake,
        plan_llm=fake,
        fetch_llm=fake,
        analyse_llm=fake,
        canonical_llm=fake,
        brief_llm=fake,
        output_dir=tmp_path,
        enable_plan_approval=True,
        min_postings=5,
    )
    cfg = {"configurable": {"thread_id": "phase4-approve"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore, India",
        seniority="Mid-level",
        remote="hybrid",
        currency="INR",
    )

    paused = graph.invoke({"request": req}, config=cfg)
    assert "__interrupt__" in paused
    assert graph.get_state(cfg).next == ("approve_plan",)
    assert "plan" in paused["__interrupt__"][0].value

    resumed = graph.invoke(
        Command(resume={"title_variants": ["Analytics Engineer"]}),
        config=cfg,
    )
    assert resumed["plan_approved"] is True
    assert resumed["plan"].title_variants == ["Analytics Engineer"]
    assert fake.tool_call_history[0][0]["title"] == "Analytics Engineer"


def test_broaden_search_relaxes_days_when_synonyms_and_location_exhausted():
    # Two-word unknown role with country-wide scope exhausts synonyms immediately -> extends days 30 -> 60 -> 90
    state = ScoutState(
        plan=SearchPlan(
            title_variants=["Firmware Engineer"],
            country_code="us",
            where="",
            max_days_old=30,
        ),
        retries=0,
    )
    step1 = broaden_search(state)
    assert step1["retries"] == 1
    assert step1["plan"].max_days_old == 60
    assert "30 to 60" in step1["run_notes"][0]

    step2 = broaden_search(ScoutState(plan=step1["plan"], retries=1))
    assert step2["retries"] == 2
    assert step2["plan"].max_days_old == 90
    assert "60 to 90" in step2["run_notes"][0]
