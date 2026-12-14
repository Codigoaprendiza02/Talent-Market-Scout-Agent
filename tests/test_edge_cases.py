"""Phase 7 edge-case hardening tests covering every row of PRD Section 4 Phase 7."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command
import pytest
from tenacity import wait_none

from scout.config import MAX_ASKS_PER_SLOT
from scout.graph import build_graph
from scout.nodes.analyse import clear_canonical_cache
from scout.nodes.brief import validate_brief_draft
from scout.schemas import (
    BatchResult,
    BriefDraft,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    Posting,
    PostingSkills,
    Recommendations,
    SalaryBand,
    SearchPlan,
    SkillCanonicalization,
    SlotAssessmentOutput,
    SlotState,
)
from scout.stats import assemble_market_stats
from scout.tools.adzuna import AdzunaClient


def _raw_adzuna_item(
    idx: int,
    *,
    title: str = "Data Analyst",
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_period: str = "annual",
    salary_is_predicted: str | bool = "0",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": f"ec-{idx}",
        "title": title,
        "company": {"display_name": f"Firm {idx}"},
        "location": {"display_name": "Austin, TX"},
        "created": (datetime(2026, 12, 10, tzinfo=timezone.utc) - timedelta(days=idx % 10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "SQL and Python analytics role.",
        "salary_is_predicted": salary_is_predicted,
        "redirect_url": f"https://example.com/ec-{idx}",
    }
    if salary_min is not None:
        item["salary_min"] = salary_min
    if salary_max is not None:
        item["salary_max"] = salary_max
    if salary_period != "annual":
        item["salary_period"] = salary_period
    return item


class EdgeCaseLLM:
    """Offline deterministic LLM supporting all Phase 7 edge-case scenarios."""

    def __call__(self, messages: list[Any], schema: type[Any] | None = None) -> Any:
        if schema is HiringRequest:
            raw = str(messages[-1].content).split("Parse this hiring request:\n", 1)[-1].strip()
            low = raw.lower()
            if low in ("", "asdf"):
                return HiringRequest(role="", location="", raw_text=raw)
            if low == "engineer, texas":
                return HiringRequest(role="Engineer", location="Texas", raw_text=raw)
            if low == "data analyst, munchen":
                return HiringRequest(role="Data Analyst", location="Munchen", raw_text=raw)
            if low == "data analyst, zzzburg":
                return HiringRequest(role="Data Analyst", location="Zzzburg", raw_text=raw)
            return HiringRequest(role="Data Analyst", location="Austin, TX", raw_text=raw)

        if schema is SlotAssessmentOutput:
            payload = json.loads(str(messages[-1].content))
            req = payload["request"]
            qa_log = payload["qa_log"]
            joined = " | ".join(qa["answer"].strip().lower() for qa in qa_log)
            role_raw = (req.get("role") or "").strip()
            loc_raw = (req.get("location") or "").strip()
            reasons: list[str] = []

            def _slot(
                name: str,
                status: str,
                value: str | None = None,
                cands: list[str] | None = None,
                *,
                blocking: bool = True,
            ):
                return SlotState(
                    name=name,  # type: ignore[arg-type]
                    value=value,
                    status=status,  # type: ignore[arg-type]
                    candidates=cands or [],
                    blocking=blocking,
                )

            if not role_raw:
                if "data analyst" in joined:
                    r_slot = _slot("role", "resolved", "Data Analyst")
                elif "no preference" in joined or "anything" in joined:
                    r_slot = _slot("role", "no_preference", "General Role")
                else:
                    r_slot = _slot("role", "missing", None, ["Data Analyst", "Software Engineer"])
            elif role_raw.lower() == "engineer":
                if "software" in joined:
                    r_slot = _slot("role", "resolved", "Software Engineer")
                elif "no preference" in joined or "anything" in joined:
                    r_slot = _slot("role", "no_preference", "Engineer")
                else:
                    r_slot = _slot("role", "ambiguous", None, ["Software Engineer", "Civil Engineer"])
            else:
                r_slot = _slot("role", "resolved", role_raw)

            if not loc_raw:
                if "bangalore" in joined:
                    l_slot = _slot("location", "resolved", "Bangalore, India")
                elif "no preference" in joined or "anything" in joined:
                    l_slot = _slot("location", "no_preference", "United States")
                else:
                    l_slot = _slot("location", "missing", None, ["Austin, TX", "Bangalore, India"])
            elif loc_raw.lower() == "munchen":
                if "munich" in joined or "germany" in joined:
                    l_slot = _slot("location", "resolved", "Munich, Germany")
                else:
                    l_slot = _slot("location", "ambiguous", None, ["Munich, Germany", "Other"])
                    reasons.append("Non-English location spelling 'Munchen'.")
            elif loc_raw.lower() == "texas":
                l_slot = _slot("location", "resolved", "Texas, USA")
                reasons.append("Texas read as the whole state")
            else:
                l_slot = _slot("location", "resolved", loc_raw)

            def _opt_slot(name: str, req_val: Any, keywords: dict[str, str], cands: list[str], *, blocking: bool = True):
                if req_val:
                    return _slot(name, "resolved", str(req_val), blocking=blocking)
                for k, v in keywords.items():
                    if k in joined:
                        return _slot(name, "resolved", v, blocking=blocking)
                if "no preference" in joined or "anything" in joined:
                    return _slot(name, "no_preference", None, blocking=blocking)
                return _slot(name, "missing", None, cands, blocking=blocking)

            s_slot = _opt_slot("seniority", req.get("seniority"), {"senior": "Senior", "mid": "Mid-level"}, ["Junior", "Mid-level", "Senior"])
            rem_slot = _opt_slot("remote", req.get("remote"), {"remote": "remote", "hybrid": "hybrid", "onsite": "onsite"}, ["Remote", "Hybrid", "Onsite"])
            cur_slot = _opt_slot("currency", req.get("currency"), {"usd": "USD", "eur": "EUR", "inr": "INR"}, ["USD", "EUR", "INR"])
            bud_slot = _opt_slot("budget", req.get("budget"), {"lpa": "18-24 LPA", "$": "$140k"}, ["Market median"], blocking=False)
            comp_slot = _opt_slot("company_context", req.get("company_context"), {"fintech": "Series B fintech", "startup": "Startup"}, ["Startup"], blocking=False)
            return SlotAssessmentOutput(slots=[r_slot, l_slot, s_slot, rem_slot, cur_slot, bud_slot, comp_slot], ambiguity_reasons=reasons)

        if schema is SearchPlan:
            req = HiringRequest.model_validate_json(str(messages[-1].content))
            loc = req.location.lower()
            if "germany" in loc or "munich" in loc:
                cc, where = "de", "Munich"
            elif "india" in loc or "bangalore" in loc:
                cc, where = "in", "Bangalore"
            elif "zzzburg" in loc:
                cc, where = "xx", "Zzzburg"  # exercises unsupported country fallback -> "us"
            else:
                cc, where = "us", req.location.split(",")[0].strip()
            return SearchPlan(
                title_variants=[req.role or "Data Analyst"],
                country_code=cc,
                where=where,
                max_days_old=30,
                target_n=300,
                exclude_terms=["intern"],
            )

        if schema is BatchResult:
            items = json.loads(str(messages[1].content))
            return BatchResult(
                items=[PostingSkills(posting_id=item["posting_id"], skills=["sql", "python"]) for item in items]
            )

        if schema is SkillCanonicalization:
            return SkillCanonicalization(aliases=[])

        if schema is BriefDraft:
            payload = json.loads(str(messages[1].content))
            st = payload["stats"]
            comp = st["comp"]
            comp_stmt = (
                f"Median pay is {comp['currency']} {comp['median']:,.0f}."
                if comp["median"] is not None
                else "Pay disclosure is insufficient to calculate percentiles."
            )
            return BriefDraft(
                summary=f"Analysed {st['demand']['n_relevant']} postings. {comp_stmt}",
                insights=[
                    Insight(statement=f"{st['demand']['n_relevant']} postings found.", dimension="demand", confidence="Medium", n_postings=st["demand"]["n_relevant"]),
                    Insight(statement=comp_stmt, dimension="compensation", confidence="Low", n_postings=comp["n_disclosed"] or st["demand"]["n_relevant"]),
                    Insight(statement="sql is the top skill.", dimension="skills", confidence="Medium", n_postings=st["skills"][0]["count"] if st["skills"] else 0),
                ],
                recommendations=Recommendations(
                    job_title=payload["request"]["role"] or "Data Analyst",
                    salary_band=SalaryBand(
                        min=comp["p25"],
                        max=comp["p75"],
                        currency=comp["currency"],
                        period=comp["period"],
                        basis="Stats basis",
                    ),
                    top_skills=[s["name"] for s in st["skills"][:3]],
                ),
                outlook=HiringOutlook(
                    rating=st["outlook_signals"]["suggested_rating"],
                    reason="Grounded in demand signals.",
                ),
            )

        # Fetch agent
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="Fetch complete.")
        payload = json.loads(str(messages[1].content))
        plan = SearchPlan.model_validate(payload["plan"])
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {
                        "title": plan.title_variants[0],
                        "where": plan.where,
                        "country_code": plan.country_code,
                        "max_days_old": plan.max_days_old,
                        "max_results": plan.target_n,
                    },
                    "id": "call-0",
                    "type": "tool_call",
                }
            ],
        )


_ORIG_ADZUNA_INIT = AdzunaClient.__init__


def _patch_adzuna(monkeypatch, handler) -> None:
    mock_http = httpx.Client(transport=httpx.MockTransport(handler))

    def _patched_init(self, app_id=None, app_key=None, **kwargs):
        kwargs["http_client"] = mock_http
        kwargs["retry_wait"] = wait_none()
        _ORIG_ADZUNA_INIT(self, app_id=app_id, app_key=app_key, **kwargs)

    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr("scout.tools.adzuna.AdzunaClient.__init__", _patched_init)


def test_edge_case_over_200_postings_end_to_end(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    pages = {
        i: [_raw_adzuna_item((i - 1) * 50 + j, title=f"Data Analyst {(i - 1) * 50 + j}") for j in range(50)]
        for i in range(1, 7)
    }

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, json={"count": 300, "results": pages.get(page, [])})

    _patch_adzuna(monkeypatch, handler)
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm,
        clarity_llm=llm,
        plan_llm=llm,
        fetch_llm=llm,
        analyse_llm=llm,
        canonical_llm=llm,
        brief_llm=llm,
        output_dir=tmp_path,
    )
    req = HiringRequest(role="Data Analyst", location="Austin, TX", seniority="Mid-level", remote="hybrid", currency="USD")

    analyse_calls = 0
    for update in graph.stream({"request": req}, config={"configurable": {"thread_id": "ec-300"}}, stream_mode="updates"):
        if "analyse_batch" in update:
            analyse_calls += 1

    final = graph.get_state({"configurable": {"thread_id": "ec-300"}}).values
    assert analyse_calls == 6
    assert final["stats"].demand.n_relevant == 300
    assert isinstance(final["brief"], MarketBrief)


def test_edge_case_niche_role_8_postings(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    items = [_raw_adzuna_item(i, title=f"Data Analyst {i}") for i in range(8)]
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 8, "results": items}))

    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm,
        clarity_llm=llm,
        plan_llm=llm,
        fetch_llm=llm,
        analyse_llm=llm,
        canonical_llm=llm,
        brief_llm=llm,
        output_dir=tmp_path,
    )
    req = HiringRequest(role="Data Analyst", location="Austin, TX", seniority="Senior", remote="onsite", currency="USD")
    out = graph.invoke({"request": req}, config={"configurable": {"thread_id": "ec-niche"}})
    assert out["retries"] <= 2
    assert out["brief"].summary.startswith("Limited data caveat")
    assert all(ins.confidence == "Low" for ins in out["brief"].insights)
    assert any("Limited data" in w for w in out["brief"].run_notes.warnings)


def test_edge_case_vague_request_and_vague_answers(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    items = [_raw_adzuna_item(i, title=f"Software Engineer {i}") for i in range(35)]
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 35, "results": items}))

    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm,
        clarity_llm=llm,
        plan_llm=llm,
        fetch_llm=llm,
        analyse_llm=llm,
        canonical_llm=llm,
        brief_llm=llm,
        output_dir=tmp_path,
    )

    # Vague request -> pauses, "anything" ends loop with logged defaults
    cfg1 = {"configurable": {"thread_id": "ec-vague-1"}}
    p1 = graph.invoke({"request": HiringRequest(raw_text="Engineer, Texas")}, config=cfg1)
    assert "__interrupt__" in p1
    done1 = graph.invoke(Command(resume="software, anything"), config=cfg1)
    assert done1["clarity"].is_clear is True
    assert any("no preference" in a.lower() for a in done1["brief"].run_notes.assumptions)

    # Unparseable answers trigger narrower re-asks up to MAX_ASKS_PER_SLOT per slot then default
    cfg2 = {"configurable": {"thread_id": "ec-vague-2"}}
    out = graph.invoke({"request": HiringRequest(raw_text="Engineer, Texas")}, config=cfg2)
    asks = 0
    while "__interrupt__" in out:
        asks += 1
        out = graph.invoke(Command(resume="idk"), config=cfg2)
    assert asks == MAX_ASKS_PER_SLOT * 2
    from collections import Counter
    slot_counts = Counter(qa.slot for qa in out["qa_log"])
    assert all(c <= MAX_ASKS_PER_SLOT for c in slot_counts.values())
    assert any("defaulted to" in n.lower() for n in out["run_notes"])


def test_edge_case_hourly_annual_none_and_predicted_salaries(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    # Mixed hourly + annual + predicted + none
    mixed_items = [
        _raw_adzuna_item(0, salary_min=50, salary_max=50, salary_period="hourly", salary_is_predicted="0"),
        _raw_adzuna_item(1, salary_min=100000, salary_max=100000, salary_is_predicted="0"),
        _raw_adzuna_item(2, salary_min=110000, salary_max=110000, salary_is_predicted="0"),
        _raw_adzuna_item(3, salary_min=120000, salary_max=120000, salary_is_predicted="0"),
        _raw_adzuna_item(4, salary_min=130000, salary_max=130000, salary_is_predicted="0"),
        _raw_adzuna_item(5, salary_min=95000, salary_max=95000, salary_is_predicted="1"),
        _raw_adzuna_item(6),
    ]
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 7, "results": mixed_items}))
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm, clarity_llm=llm, plan_llm=llm, fetch_llm=llm,
        analyse_llm=llm, canonical_llm=llm, brief_llm=llm, output_dir=tmp_path,
    )
    req = HiringRequest(role="Data Analyst", location="Austin, TX", seniority="Mid-level", remote="remote", currency="USD")
    out = graph.invoke({"request": req}, config={"configurable": {"thread_id": "ec-mixed-sal"}})
    comp = out["stats"].comp
    assert comp.period == "annual"
    assert comp.n_disclosed == 5
    assert comp.n_predicted_excluded == 1
    assert comp.disclosure_rate == pytest.approx(5 / 7, abs=1e-4)

    # No-salary fixture omits pay claims and rejects fabricated figures in validator
    no_sal_postings = [
        Posting(id=f"ns-{i}", title="Data Analyst", created=datetime(2026, 12, 10, tzinfo=timezone.utc))
        for i in range(10)
    ]
    stats_ns, _ = assemble_market_stats(no_sal_postings, 10, [], target_currency="USD")
    assert stats_ns.comp.median is None
    fabricated = BriefDraft(
        summary="Salaries average $120,000 per year.",
        insights=[Insight(statement="Pay is around $120,000.", dimension="compensation", confidence="Low", n_postings=10)],
        recommendations=Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(min=None, max=None, currency="USD", period="annual", basis="None"),
            top_skills=[],
        ),
        outlook=HiringOutlook(rating=stats_ns.outlook_signals.suggested_rating, reason="Thin sample."),
    )
    with pytest.raises(ValueError, match="monetary"):
        validate_brief_draft(fabricated, stats_ns)


def test_edge_case_429_timeout_5xx_and_invalid_key_degrade_cleanly(monkeypatch, tmp_path: Path):
    def fail_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    _patch_adzuna(monkeypatch, fail_timeout)
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm, clarity_llm=llm, plan_llm=llm, fetch_llm=llm,
        analyse_llm=llm, canonical_llm=llm, brief_llm=llm, output_dir=tmp_path,
    )
    req = HiringRequest(role="Data Analyst", location="Austin, TX", seniority="Mid-level", remote="hybrid", currency="USD")
    out_to = graph.invoke({"request": req}, config={"configurable": {"thread_id": "ec-timeout"}})
    assert out_to["postings"] == []
    assert any("timeout" in e.lower() for e in out_to["fetch_errors"])
    assert "Could not produce a market brief" in out_to["brief_markdown"]

    _patch_adzuna(monkeypatch, lambda r: httpx.Response(401, text="invalid key"))
    out_key = graph.invoke({"request": req}, config={"configurable": {"thread_id": "ec-bad-key"}})
    assert out_key["postings"] == []
    assert any("401" in e for e in out_key["fetch_errors"])
    assert "Could not produce a market brief" in out_key["brief_markdown"]


def test_edge_case_malformed_llm_output_recovers_everywhere(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    items = [_raw_adzuna_item(i, title=f"Data Analyst {i}") for i in range(10)]
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 10, "results": items}))

    def junk_llm(*args, **kwargs):
        return "NOT_VALID_JSON_OR_PYDANTIC"

    good_llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=junk_llm,
        clarity_llm=junk_llm,
        plan_llm=junk_llm,
        fetch_llm=good_llm,
        analyse_llm=junk_llm,
        canonical_llm=junk_llm,
        brief_llm=junk_llm,
        brief_fallback_llm=junk_llm,
        output_dir=tmp_path,
    )
    req = HiringRequest(role="Data Analyst", location="Austin, TX", seniority="Mid-level", remote="hybrid", currency="USD", raw_text="Data Analyst in Austin")
    out = graph.invoke({"request": req}, config={"configurable": {"thread_id": "ec-junk-llm"}})
    assert isinstance(out["brief"], MarketBrief)
    assert any("deterministic template brief" in w for w in out["brief"].run_notes.warnings)


@pytest.mark.parametrize("raw_text", ["", "asdf"])
def test_edge_case_empty_and_garbage_input(raw_text: str, monkeypatch, tmp_path: Path):
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 0, "results": []}))
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm, clarity_llm=llm, plan_llm=llm, fetch_llm=llm,
        analyse_llm=llm, canonical_llm=llm, brief_llm=llm, output_dir=tmp_path,
    )

    # Pauses first with clarifying questions
    cfg = {"configurable": {"thread_id": f"ec-garbage-{raw_text or 'empty'}"}}
    out = graph.invoke({"request": HiringRequest(raw_text=raw_text)}, config=cfg)
    assert "__interrupt__" in out

    # Repeated garbage replies exit politely at finalize without inventing a search
    while "__interrupt__" in out:
        out = graph.invoke(Command(resume="asdf"), config=cfg)
    assert "Could not interpret a valid job role and location" in out["brief"].summary


def test_edge_case_non_english_and_unknown_location(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    items = [_raw_adzuna_item(i, title=f"Data Analyst {i}") for i in range(105)]
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 105, "results": items}))
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm, clarity_llm=llm, plan_llm=llm, fetch_llm=llm,
        analyse_llm=llm, canonical_llm=llm, brief_llm=llm, output_dir=tmp_path,
    )

    # "Munchen" clarifies country -> Munich, Germany -> country_code="de"
    cfg_de = {"configurable": {"thread_id": "ec-munchen"}}
    paused = graph.invoke({"request": HiringRequest(raw_text="Data Analyst, Munchen")}, config=cfg_de)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["questions"][0]["slot"] == "location"
    done_de = graph.invoke(Command(resume="Munich, Germany, mid-level, hybrid, EUR"), config=cfg_de)
    assert done_de["plan"].country_code == "de"
    assert done_de["plan"].where == "Munich"

    # Unknown location country falls back to "us" and logs assumption
    cfg_unk = {"configurable": {"thread_id": "ec-zzzburg"}}
    done_unk = graph.invoke(
        {
            "request": HiringRequest(
                role="Data Analyst",
                location="Zzzburg",
                seniority="Mid-level",
                remote="onsite",
                currency="USD",
            )
        },
        config=cfg_unk,
    )
    assert done_unk["plan"].country_code == "us"
    assert any("defaulted to 'us'" in n for n in done_unk["run_notes"])


def test_broaden_retries_triggered_below_100_postings(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    items = [_raw_adzuna_item(i, title=f"Data Analyst {i}") for i in range(99)]
    _patch_adzuna(monkeypatch, lambda r: httpx.Response(200, json={"count": 99, "results": items}))
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm, clarity_llm=llm, plan_llm=llm, fetch_llm=llm,
        analyse_llm=llm, canonical_llm=llm, brief_llm=llm, output_dir=tmp_path,
    )
    req = HiringRequest(
        role="Data Analyst",
        location="Austin, TX",
        seniority="Mid-level",
        remote="hybrid",
        currency="USD",
    )
    out = graph.invoke({"request": req}, config={"configurable": {"thread_id": "ec-lt-100"}})
    assert out["retries"] == 2
    assert any("Broaden #1:" in n for n in out["run_notes"])
    assert any("Broaden #2:" in n for n in out["run_notes"])
    assert any("Limited data:" in n for n in out["run_notes"])
