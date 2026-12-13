"""Phase 0 sanity tests (offline)."""

from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


def test_config_imports():
    from scout.config import (
        ADZUNA_BASE_URL,
        BRIEF_MODEL,
        EXTRACTION_MODEL,
        FALLBACK_MODEL,
        MIN_POSTINGS,
    )

    assert ADZUNA_BASE_URL.startswith("https://")
    assert EXTRACTION_MODEL
    assert BRIEF_MODEL
    assert FALLBACK_MODEL
    assert MIN_POSTINGS > 0


def test_toy_interrupt_and_resume():
    class ToyState(TypedDict, total=False):
        prompt: str
        answer: str

    def ask_human(state: ToyState) -> ToyState:
        reply = interrupt({"question": state["prompt"]})
        return {"answer": str(reply)}

    builder = StateGraph(ToyState)
    builder.add_node("ask_human", ask_human)
    builder.add_edge(START, "ask_human")
    builder.add_edge("ask_human", END)
    graph = builder.compile(checkpointer=MemorySaver())

    cfg = {"configurable": {"thread_id": "test-phase0-thread"}}
    paused = graph.invoke({"prompt": "Which role?"}, config=cfg)
    assert "__interrupt__" in paused
    assert graph.get_state(cfg).next == ("ask_human",)

    resumed = graph.invoke(Command(resume="Data Analyst"), config=cfg)
    assert resumed["answer"] == "Data Analyst"
    assert graph.get_state(cfg).next == ()
