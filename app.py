"""Minimal Streamlit UI for Talent Market Scout Agent (text input -> pause/resume -> brief)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any
import uuid

from langgraph.types import Command
import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    for _secret_key, _secret_val in st.secrets.items():
        if isinstance(_secret_val, (str, int, float, bool)) and _secret_key not in os.environ:
            os.environ[_secret_key] = str(_secret_val)
except Exception:
    pass

from scout.graph import build_graph
from scout.schemas import HiringRequest, MarketBrief

_OPTIONAL_SLOTS = {"budget", "company_context"}


@st.cache_resource
def get_compiled_graph(enable_plan_approval: bool = False):
    """Build and cache the graph so MemorySaver persists across Streamlit reruns."""
    return build_graph(enable_plan_approval=enable_plan_approval)


def build_hiring_request_from_text(raw_text: str) -> HiringRequest:
    """Create an unparsed HiringRequest from free-text user input for intake()."""
    return HiringRequest(raw_text=raw_text.strip())


def build_hiring_request(
    role: str,
    location: str,
    seniority: str = "",
    remote: str = "",
    currency: str = "",
    budget: str = "",
    company_context: str = "",
) -> HiringRequest:
    """Build a normalized HiringRequest from structured fields."""
    parts = [
        p.strip()
        for p in (role, location, seniority, remote, currency, budget, company_context)
        if p and p.strip()
    ]
    return HiringRequest(
        role=role.strip(),
        location=location.strip(),
        seniority=seniority.strip() or None,
        remote=remote.strip().lower() or None,  # type: ignore[arg-type]
        currency=currency.strip().upper() or None,
        budget=budget.strip() or None,
        company_context=company_context.strip() or None,
        raw_text=", ".join(parts),
    )


def run_graph_step(
    graph: Any,
    stream_input: Any,
    thread_id: str,
    on_node: Any | None = None,
) -> tuple[str, dict[str, Any] | None, list[str], dict[str, Any] | None]:
    """Stream graph updates until an interrupt or completion."""
    config = {"configurable": {"thread_id": thread_id}}
    nodes_completed: list[str] = []
    interrupt_payload: dict[str, Any] | None = None

    for update in graph.stream(stream_input, config=config, stream_mode="updates"):
        if "__interrupt__" in update:
            intr = update["__interrupt__"][0]
            interrupt_payload = getattr(intr, "value", intr)
            break
        for node_name in update:
            nodes_completed.append(node_name)
            if on_node is not None:
                on_node(node_name)

    if interrupt_payload is not None:
        return "paused", interrupt_payload, nodes_completed, None

    final_state = dict(graph.get_state(config).values)
    return "done", None, nodes_completed, final_state


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "phase": "idle",
        "thread_id": "",
        "enable_plan_approval": False,
        "interrupt_payload": None,
        "node_trace": [],
        "qa_history": [],
        "final_state": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _execute_stream(stream_input: Any) -> None:
    graph = get_compiled_graph(st.session_state["enable_plan_approval"])
    with st.status("Running Talent Market Scout...", expanded=True) as status:
        def _log_node(name: str) -> None:
            st.write(f"Completed: `{name}`")

        phase, payload, nodes, final_state = run_graph_step(
            graph,
            stream_input,
            st.session_state["thread_id"],
            on_node=_log_node,
        )
        st.session_state["node_trace"].extend(nodes)
        st.session_state["phase"] = phase
        st.session_state["interrupt_payload"] = payload
        st.session_state["final_state"] = final_state
        status.update(
            label="Waiting for clarification..." if phase == "paused" else "Market brief ready",
            state="running" if phase == "paused" else "complete",
        )


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="centered")
    _init_session_state()

    st.title("Talent Market Scout Agent")
    st.caption(
        "Describe who you want to hire. If any mandatory details "
        "(role, location, seniority, work mode, currency) are missing, the agent will pause and ask."
    )

    with st.form("scout_request_form"):
        raw_text = st.text_area(
            "Hiring request",
            placeholder=(
                "e.g. Looking for a Senior Data Analyst in Bangalore, hybrid, INR. "
                "Budget 18-24 LPA at a Series B fintech startup."
            ),
            height=100,
        )
        approve_plan = st.checkbox("Pause to review/edit search plan", value=False)
        submitted = st.form_submit_button("Run")

    if submitted:
        st.session_state["thread_id"] = f"ui-{uuid.uuid4().hex[:8]}"
        st.session_state["enable_plan_approval"] = approve_plan
        st.session_state["node_trace"] = []
        st.session_state["qa_history"] = []
        st.session_state["final_state"] = None
        req = build_hiring_request_from_text(raw_text)
        _execute_stream({"request": req})
        st.rerun()

    if st.session_state["phase"] == "paused" and st.session_state["interrupt_payload"]:
        payload = st.session_state["interrupt_payload"]

        if st.session_state["qa_history"]:
            with st.expander("Previous clarification answers", expanded=False):
                for item in st.session_state["qa_history"]:
                    st.write(f"Round {item['round']} ({item['slot']}): {item['question']} -> **{item['answer']}**")

        if "questions" in payload:
            round_num = payload.get("round", 1)
            questions = payload["questions"]
            st.subheader(f"Clarification Needed (Round {round_num})")
            with st.form(f"clarify_form_{round_num}"):
                selections: dict[str, tuple[str, str]] = {}
                for idx, q in enumerate(questions):
                    slot = q["slot"]
                    is_opt = slot in _OPTIONAL_SLOTS
                    tail = "Skip / Not specified" if is_opt else "No preference"
                    opts = [*q.get("options", []), "Other", tail]
                    choice = st.radio(
                        q["text"],
                        opts,
                        index=len(opts) - 1 if is_opt else 0,
                        key=f"radio_{round_num}_{idx}_{slot}",
                    )
                    custom = st.text_input(
                        f"Or type custom value for {slot} (optional override):",
                        key=f"other_{round_num}_{idx}_{slot}",
                    )
                    selections[slot] = (choice, custom)
                resumed = st.form_submit_button("Resume")

            if resumed:
                answers: dict[str, str] = {}
                missing_other: list[str] = []
                for q in questions:
                    slot = q["slot"]
                    choice, custom = selections[slot]
                    custom_val = custom.strip()
                    if custom_val:
                        ans = custom_val
                    elif choice == "Other":
                        missing_other.append(slot)
                        ans = ""
                    elif choice in ("No preference", "Skip / Not specified"):
                        ans = "no preference"
                    else:
                        ans = choice
                    answers[slot] = ans
                if missing_other:
                    st.warning(
                        f"Please type a value for {', '.join(missing_other)} or select one of the listed options."
                    )
                    st.stop()
                for q in questions:
                    slot = q["slot"]
                    st.session_state["qa_history"].append(
                        {"round": round_num, "slot": slot, "question": q["text"], "answer": answers[slot]}
                    )
                _execute_stream(Command(resume=answers))
                st.rerun()

        elif "plan" in payload:
            st.subheader("Approve or Edit Search Plan")
            with st.form("plan_approval_form"):
                edited_text = st.text_area(
                    "SearchPlan JSON",
                    value=json.dumps(payload["plan"], indent=2),
                    height=220,
                )
                approved = st.form_submit_button("Approve")
            if approved:
                try:
                    resume_plan = json.loads(edited_text)
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON: {exc}")
                    st.stop()
                _execute_stream(Command(resume=resume_plan))
                st.rerun()

    if st.session_state["phase"] == "done" and st.session_state["final_state"]:
        final_state = st.session_state["final_state"]
        brief: MarketBrief | None = final_state.get("brief")
        md: str = final_state.get("brief_markdown", "")
        if md:
            st.markdown(md)
        if brief is not None:
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download JSON",
                data=brief.model_dump_json(indent=2),
                file_name="brief.json",
                mime="application/json",
            )
            dl2.download_button(
                "Download Markdown",
                data=md,
                file_name="brief.md",
                mime="text/markdown",
            )
        with st.expander("Run notes & Node trace"):
            if brief is not None:
                st.json(brief.run_notes.model_dump())
            st.write("Node trace:", " -> ".join(st.session_state["node_trace"]))


if __name__ == "__main__":
    main()
