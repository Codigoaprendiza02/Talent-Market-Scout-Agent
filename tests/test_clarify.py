"""Phase 3 tests: graph topology, full-detail slot QA loop, and pause/resume."""

import json
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command
import pytest

from scout.config import MAX_ASKS_PER_SLOT, SAFETY_MAX_ROUNDS
from scout.graph import build_graph
from scout.nodes.clarify import route_after_clarity
from scout.schemas import (
    ClarityAssessment,
    ClarityQuestion,
    HiringRequest,
    ScoutState,
    SearchPlan,
    SlotAssessmentOutput,
    SlotState,
)


def _slot(
    name: str,
    status: str,
    value: str | None = None,
    candidates: list[str] | None = None,
    *,
    blocking: bool | None = None,
) -> SlotState:
    return SlotState(
        name=name,  # type: ignore[arg-type]
        value=value,
        status=status,  # type: ignore[arg-type]
        candidates=candidates or [],
        blocking=(name in ("role", "location", "seniority", "remote", "currency"))
        if blocking is None
        else blocking,
    )


class ScriptedLLM:
    """Deterministic fake LLM supporting HiringRequest and all-slot SlotAssessmentOutput."""

    def __call__(self, messages: list[Any], schema: type[Any]) -> Any:
        text = str(messages[-1].content)

        if schema is HiringRequest:
            raw = text.split("Parse this hiring request:\n", 1)[-1].strip()
            lower = raw.lower()
            if lower == "senior data analyst, bangalore, hybrid, inr":
                return HiringRequest(
                    role="Data Analyst",
                    location="Bangalore",
                    seniority="Senior",
                    remote="hybrid",
                    currency="INR",
                    raw_text=raw,
                )
            if lower == "senior data analyst, springfield, remote, usd":
                return HiringRequest(
                    role="Data Analyst",
                    location="Springfield",
                    seniority="Senior",
                    remote="remote",
                    currency="USD",
                    raw_text=raw,
                )
            if lower == "data analyst, bangalore":
                return HiringRequest(role="Data Analyst", location="Bangalore", raw_text=raw)
            if lower == "engineer, texas":
                return HiringRequest(role="Engineer", location="Texas", raw_text=raw)
            if lower == "engineer":
                return HiringRequest(role="Engineer", location="", raw_text=raw)
            return HiringRequest(role="", location="", raw_text=raw)

        if schema is SlotAssessmentOutput:
            payload = json.loads(text)
            req = payload["request"]
            qa_log = payload["qa_log"]
            answers_by_slot: dict[str, list[str]] = {}
            all_answers: list[str] = []
            for qa in qa_log:
                ans = qa["answer"].strip().lower()
                answers_by_slot.setdefault(qa["slot"], []).append(ans)
                all_answers.append(ans)
            joined = " | ".join(all_answers)

            role_raw = (req.get("role") or "").strip()
            loc_raw = (req.get("location") or "").strip()
            reasons: list[str] = []

            def _slot_has_no_pref(slot_name: str) -> bool:
                slot_ans = " | ".join(answers_by_slot.get(slot_name, []))
                return any(
                    tok in slot_ans
                    for tok in ("no preference", "any", "doesn't matter", "local")
                )

            # 1. Role
            if role_raw.lower() == "data analyst":
                role_slot = _slot("role", "resolved", "Data Analyst")
            elif role_raw.lower() == "engineer":
                if _slot_has_no_pref("role"):
                    role_slot = _slot("role", "no_preference", "Engineer")
                elif "software" in joined:
                    role_slot = _slot("role", "resolved", "Software Engineer")
                elif "tech stuff" in joined:
                    role_slot = _slot(
                        "role",
                        "ambiguous",
                        None,
                        ["Software Engineer", "Data Engineer", "DevOps Engineer"],
                    )
                    reasons.append("Role hint 'tech stuff' still spans multiple engineering tracks.")
                else:
                    role_slot = _slot(
                        "role",
                        "ambiguous",
                        None,
                        ["Software Engineer", "Civil Engineer", "Mechanical Engineer", "Electrical Engineer"],
                    )
                    reasons.append("Broad role term 'Engineer'.")
            elif not role_raw:
                if "software" in joined:
                    role_slot = _slot("role", "resolved", "Software Engineer")
                elif _slot_has_no_pref("role"):
                    role_slot = _slot("role", "no_preference", "General Role")
                else:
                    role_slot = _slot(
                        "role",
                        "missing",
                        None,
                        ["Software Engineer", "Data Analyst", "Product Manager"],
                    )
            else:
                role_slot = _slot("role", "resolved", role_raw)

            # 2. Location
            if loc_raw.lower() == "bangalore":
                loc_slot = _slot("location", "resolved", "Bangalore, India")
            elif loc_raw.lower() == "texas":
                loc_slot = _slot("location", "resolved", "Texas, USA")
                reasons.append("Texas read as the whole state")
            elif loc_raw.lower() == "springfield":
                if "springfield, il" in joined or "illinois" in joined:
                    loc_slot = _slot("location", "resolved", "Springfield, IL, USA")
                elif _slot_has_no_pref("location"):
                    loc_slot = _slot("location", "no_preference", "United States")
                else:
                    loc_slot = _slot(
                        "location",
                        "ambiguous",
                        None,
                        ["Springfield, IL", "Springfield, MA", "Springfield, MO"],
                    )
                    reasons.append("Multiple cities named Springfield.")
            elif not loc_raw:
                if "austin" in joined:
                    loc_slot = _slot("location", "resolved", "Austin, TX, USA")
                elif _slot_has_no_pref("location"):
                    loc_slot = _slot("location", "no_preference", "United States")
                else:
                    loc_slot = _slot(
                        "location",
                        "missing",
                        None,
                        ["Austin, TX", "Bangalore, India", "London, UK"],
                    )
            else:
                loc_slot = _slot("location", "resolved", loc_raw)

            # 3. Seniority
            if req.get("seniority"):
                sen_slot = _slot("seniority", "resolved", req["seniority"])
            elif "senior" in joined:
                sen_slot = _slot("seniority", "resolved", "Senior")
            elif "mid-level" in joined or "mid" in joined:
                sen_slot = _slot("seniority", "resolved", "Mid-level")
            elif "junior" in joined or "entry" in joined:
                sen_slot = _slot("seniority", "resolved", "Entry-level / Junior")
            elif _slot_has_no_pref("seniority"):
                sen_slot = _slot("seniority", "no_preference", None)
            else:
                sen_slot = _slot(
                    "seniority",
                    "missing",
                    None,
                    ["Entry-level / Junior", "Mid-level", "Senior", "Lead / Principal"],
                )

            # 4. Remote
            if req.get("remote"):
                rem_slot = _slot("remote", "resolved", req["remote"])
            elif "remote" in joined:
                rem_slot = _slot("remote", "resolved", "remote")
            elif "hybrid" in joined:
                rem_slot = _slot("remote", "resolved", "hybrid")
            elif "onsite" in joined:
                rem_slot = _slot("remote", "resolved", "onsite")
            elif _slot_has_no_pref("remote"):
                rem_slot = _slot("remote", "no_preference", None)
            else:
                rem_slot = _slot("remote", "missing", None, ["Remote", "Hybrid", "Onsite"])

            # 5. Currency
            if req.get("currency"):
                cur_slot = _slot("currency", "resolved", req["currency"])
            elif "inr" in joined:
                cur_slot = _slot("currency", "resolved", "INR")
            elif "usd" in joined:
                cur_slot = _slot("currency", "resolved", "USD")
            elif "gbp" in joined:
                cur_slot = _slot("currency", "resolved", "GBP")
            elif "eur" in joined:
                cur_slot = _slot("currency", "resolved", "EUR")
            elif _slot_has_no_pref("currency"):
                cur_slot = _slot("currency", "no_preference", None)
            else:
                cur_slot = _slot("currency", "missing", None, ["USD", "INR", "GBP", "EUR"])

            # 6. Budget (optional)
            if req.get("budget"):
                bud_slot = _slot("budget", "resolved", req["budget"])
            elif "lpa" in joined or "$140k" in joined:
                bud_slot = _slot("budget", "resolved", "18-24 LPA" if "lpa" in joined else "$140k")
            elif _slot_has_no_pref("budget"):
                bud_slot = _slot("budget", "no_preference", None)
            else:
                bud_slot = _slot("budget", "missing", None, ["Market median"])

            # 7. Company context (optional)
            if req.get("company_context"):
                comp_slot = _slot("company_context", "resolved", req["company_context"])
            elif "fintech" in joined:
                comp_slot = _slot("company_context", "resolved", "Series B fintech startup")
            elif _slot_has_no_pref("company_context"):
                comp_slot = _slot("company_context", "no_preference", None)
            else:
                comp_slot = _slot("company_context", "missing", None, ["Early-stage startup"])

            return SlotAssessmentOutput(
                slots=[role_slot, loc_slot, sen_slot, rem_slot, cur_slot, bud_slot, comp_slot],
                ambiguity_reasons=reasons,
            )

        raise ValueError(f"Unsupported schema: {schema}")


def _stub_plan_llm(messages: list[Any], schema: type[Any]) -> SearchPlan:
    return SearchPlan(
        title_variants=["Data Analyst"],
        country_code="us",
        where="Austin",
    )


def _stub_fetch_llm(messages: list[Any]) -> AIMessage:
    return AIMessage(content="stub fetch complete")


def _make_graph(tmp_path=None):
    fake = ScriptedLLM()
    return build_graph(
        intake_llm=fake,
        clarity_llm=fake,
        plan_llm=_stub_plan_llm,
        fetch_llm=_stub_fetch_llm,
        output_dir=tmp_path,
        enable_plan_approval=False,
    )


@pytest.fixture(autouse=True)
def _redirect_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_graph_mermaid_and_router():
    graph = _make_graph()
    mermaid = graph.get_graph().draw_mermaid()
    for node in ("intake", "assess_clarity", "clarify", "plan_search"):
        assert node in mermaid

    assert (
        route_after_clarity(ScoutState(clarity=ClarityAssessment(is_clear=True)))
        == "plan_search"
    )
    assert (
        route_after_clarity(
            ScoutState(
                clarity=ClarityAssessment(
                    is_clear=False,
                    questions=[ClarityQuestion(slot="role", text="Which role?", options=["A", "B"])],
                )
            )
        )
        == "clarify"
    )


def test_fully_specified_request_skips_pause():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "full-1"}}
    nodes_ran: list[str] = []

    for update in graph.stream(
        {"request": HiringRequest(raw_text="Senior Data Analyst, Bangalore, hybrid, INR")},
        config=cfg,
        stream_mode="updates",
    ):
        nodes_ran.extend(update.keys())

    assert "clarify" not in nodes_ran
    assert "__interrupt__" not in nodes_ran
    assert nodes_ran[:3] == ["intake", "assess_clarity", "plan_search"]
    snapshot = graph.get_state(cfg)
    assert snapshot.next == ()
    req = snapshot.values["request"]
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore, India"
    assert req.seniority == "Senior"
    assert req.remote == "hybrid"
    assert req.currency == "INR"


def test_partial_request_asks_missing_seniority_remote_currency_and_updates_request():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "partial-1"}}
    nodes_ran: list[str] = []

    for update in graph.stream(
        {"request": HiringRequest(raw_text="Data Analyst, Bangalore")},
        config=cfg,
        stream_mode="updates",
    ):
        nodes_ran.extend(update.keys())

    assert nodes_ran == ["intake", "assess_clarity", "__interrupt__"]
    paused = graph.get_state(cfg)
    assert paused.next == ("clarify",)
    questions = paused.tasks[0].interrupts[0].value["questions"]
    assert [q["slot"] for q in questions] == ["seniority", "remote", "currency"]

    for update in graph.stream(
        Command(resume={"seniority": "Mid-level", "remote": "hybrid", "currency": "INR"}),
        config=cfg,
        stream_mode="updates",
    ):
        nodes_ran.extend(update.keys())

    assert nodes_ran[:6] == [
        "intake",
        "assess_clarity",
        "__interrupt__",
        "clarify",
        "assess_clarity",
        "plan_search",
    ]
    final = graph.get_state(cfg).values
    assert final["clarity"].is_clear is True
    assert final["clarify_rounds"] == 1
    assert len(final["qa_log"]) == 3
    assert final["request"].seniority == "Mid-level"
    assert final["request"].remote == "hybrid"
    assert final["request"].currency == "INR"


def test_multi_round_qa_collects_all_five_slots_when_starting_from_engineer_only():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "all-five-1"}}

    p1 = graph.invoke({"request": HiringRequest(raw_text="Engineer")}, config=cfg)
    q1 = p1["__interrupt__"][0].value["questions"]
    assert [q["slot"] for q in q1] == ["role", "location", "seniority"]

    p2 = graph.invoke(Command(resume="software, Austin, senior"), config=cfg)
    assert "__interrupt__" in p2
    q2 = p2["__interrupt__"][0].value["questions"]
    assert [q["slot"] for q in q2] == ["remote", "currency", "budget"]

    done = graph.invoke(Command(resume="remote, USD"), config=cfg)
    assert done["clarity"].is_clear is True
    assert done["clarify_rounds"] == 2
    assert len(done["qa_log"]) == 6
    req = done["request"]
    assert req.role == "Software Engineer"
    assert req.location == "Austin, TX, USA"
    assert req.seniority == "Senior"
    assert req.remote == "remote"
    assert req.currency == "USD"


def test_two_round_narrowing_never_repeats_question_and_finishes_remaining_slots():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "eng-tx-narrow"}}

    p1 = graph.invoke({"request": HiringRequest(raw_text="Engineer, Texas")}, config=cfg)
    q1 = p1["__interrupt__"][0].value["questions"]
    assert [q["slot"] for q in q1] == ["role", "seniority", "remote"]
    assert "multiple subroles" in q1[0]["text"].lower()

    # Partial hint only for role
    p2 = graph.invoke(Command(resume={"role": "tech stuff"}), config=cfg)
    assert "__interrupt__" in p2
    q2 = p2["__interrupt__"][0].value["questions"]
    assert q2[0]["slot"] == "role"
    assert q2[0]["text"] != q1[0]["text"]
    assert "Data Engineer" in q2[0]["options"]

    p3 = graph.invoke(
        Command(resume={"role": "software", "seniority": "Mid-level", "remote": "remote"}),
        config=cfg,
    )
    assert "__interrupt__" in p3
    q3 = p3["__interrupt__"][0].value["questions"]
    assert [q["slot"] for q in q3] == ["currency", "budget", "company_context"]

    done = graph.invoke(Command(resume="USD"), config=cfg)
    assert done["clarity"].is_clear is True
    assert done["request"].role == "Software Engineer"
    assert done["request"].seniority == "Mid-level"
    assert done["request"].remote == "remote"
    assert done["request"].currency == "USD"
    assert any("Texas read as the whole state" in n for n in done["run_notes"])
    pairs = [(qa.slot, qa.question) for qa in done["qa_log"]]
    assert len(pairs) == len(set(pairs))


def test_no_preference_ends_loop_and_logs_assumptions():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "no-pref"}}

    graph.invoke({"request": HiringRequest(raw_text="Data Analyst, Bangalore")}, config=cfg)
    done = graph.invoke(Command(resume="no preference"), config=cfg)
    assert done["clarity"].is_clear is True
    assert done["clarify_rounds"] == 1
    assert done["request"].seniority is None
    assert done["request"].remote is None
    assert done["request"].currency is None
    assert sum("no preference" in n.lower() for n in done["run_notes"]) == 3


def test_repeated_off_topic_replies_default_after_max_asks():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "off-topic"}}

    out = graph.invoke({"request": HiringRequest(raw_text="Data Analyst, Bangalore")}, config=cfg)
    rounds = 0
    for reply in ("pizza", "blue", "idk", "never reached"):
        if "__interrupt__" not in out:
            break
        rounds += 1
        out = graph.invoke(Command(resume=reply), config=cfg)

    assert rounds == MAX_ASKS_PER_SLOT
    assert out["clarity"].is_clear is True
    for s in ("seniority", "remote", "currency"):
        assert out["slots"][s].status == "defaulted"
    assert any("defaulted to" in n.lower() for n in out["run_notes"])
    pairs = [(qa.slot, qa.question) for qa in out["qa_log"]]
    assert len(pairs) == len(set(pairs))


def test_only_location_ambiguous_offers_optional_personalization_and_finishes_on_location():
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": "springfield"}}

    paused = graph.invoke(
        {"request": HiringRequest(raw_text="Senior Data Analyst, Springfield, remote, USD")},
        config=cfg,
    )
    questions = paused["__interrupt__"][0].value["questions"]
    assert questions[0]["slot"] == "location"
    assert [q["slot"] for q in questions] == ["location", "budget", "company_context"]

    # Answering location with personalization resolves all in 1 round
    done = graph.invoke(
        Command(resume={"location": "Springfield, IL", "budget": "18-24 LPA", "company_context": "fintech startup"}),
        config=cfg,
    )
    assert done["clarity"].is_clear is True
    assert done["request"].location == "Springfield, IL, USA"
    assert done["request"].budget == "18-24 LPA"
    assert done["request"].company_context == "Series B fintech startup"


@pytest.mark.parametrize(
    "raw_text,replies",
    [
        ("", ["", "idk", "asdf", "still nothing", "nope", "still no"]),
        ("Engineer", ["meh", "maybe", "whatever", "no idea", "skip", "blank"]),
        ("Data Analyst, Bangalore", ["somewhere", "no preference"]),
        ("Engineer, Texas", ["tech stuff", "anything"]),
    ],
)
def test_property_any_reply_sequence_terminates_within_safety_limit(raw_text: str, replies: list[str]):
    graph = _make_graph()
    cfg = {"configurable": {"thread_id": f"prop-{hash(raw_text)}"}}

    out = graph.invoke({"request": HiringRequest(raw_text=raw_text)}, config=cfg)
    idx = 0
    while "__interrupt__" in out:
        reply = replies[idx] if idx < len(replies) else "gibberish"
        out = graph.invoke(Command(resume=reply), config=cfg)
        idx += 1
        assert idx <= SAFETY_MAX_ROUNDS

    assert out["clarity"].is_clear is True


def test_different_thread_id_does_not_resume_paused_run():
    graph = _make_graph()
    cfg_a = {"configurable": {"thread_id": "thread-a"}}
    cfg_b = {"configurable": {"thread_id": "thread-b"}}

    paused_a = graph.invoke({"request": HiringRequest(raw_text="Engineer, Texas")}, config=cfg_a)
    assert "__interrupt__" in paused_a

    # Thread B has no checkpointed state, so Command(resume=...) does not continue Thread A.
    resumed_b = graph.invoke(Command(resume="software"), config=cfg_b)
    assert "qa_log" not in resumed_b or resumed_b.get("qa_log") == []
    assert graph.get_state(cfg_a).next == ("clarify",)


@pytest.mark.parametrize(
    "umbrella_val,expected_subrole",
    [
        ("Engineer", "Civil Engineer"),
        ("Senior Engineer", "Systems Engineer"),
        ("Analyst", "Data Analyst"),
        ("Junior Analyst", "Financial Analyst"),
    ],
)
def test_umbrella_role_guard_catches_engineer_and_analyst_even_if_llm_resolves(
    umbrella_val: str,
    expected_subrole: str,
):
    from scout.nodes.clarify import assess_clarity

    def sloppy_llm(messages, schema):
        # Simulates an LLM that mistakenly marks bare "Engineer" or "Analyst" as resolved.
        return SlotAssessmentOutput(
            slots=[
                _slot("role", "resolved", umbrella_val),
                _slot("location", "resolved", "Bangalore, India"),
                _slot("seniority", "resolved", "Mid-level"),
                _slot("remote", "resolved", "hybrid"),
                _slot("currency", "resolved", "INR"),
                _slot("budget", "missing", None, ["Market median"], blocking=False),
                _slot("company_context", "missing", None, ["Startup"], blocking=False),
            ]
        )

    res = assess_clarity(
        ScoutState(request=HiringRequest(raw_text=f"{umbrella_val} in Bangalore, hybrid, INR")),
        llm=sloppy_llm,
    )
    assert res["clarity"].is_clear is False
    assert res["clarity"].questions[0].slot == "role"
    assert expected_subrole in res["clarity"].questions[0].options
    assert "multiple subroles" in res["clarity"].questions[0].text.lower()
