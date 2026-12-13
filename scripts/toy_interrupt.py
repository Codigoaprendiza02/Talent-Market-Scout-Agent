"""Phase 0 toolchain check: verify LangGraph interrupt(), Command(resume=...), and MemorySaver."""

from typing import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class ToyState(TypedDict, total=False):
    prompt: str
    answer: str


def ask_human(state: ToyState) -> ToyState:
    reply = interrupt({"question": f"Clarify: {state['prompt']}"})
    return {"answer": str(reply)}


def build_toy_graph():
    builder = StateGraph(ToyState)
    builder.add_node("ask_human", ask_human)
    builder.add_edge(START, "ask_human")
    builder.add_edge("ask_human", END)
    return builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    graph = build_toy_graph()
    config = {"configurable": {"thread_id": "phase0-toy-1"}}

    paused = graph.invoke({"prompt": "Engineer, Texas"}, config=config)
    print("Paused payload:", paused["__interrupt__"][0].value)
    print("Next node:", graph.get_state(config).next)

    resumed = graph.invoke(Command(resume="Software Engineer"), config=config)
    print("Resumed state:", resumed)
    assert resumed["answer"] == "Software Engineer"
    print("Toy interrupt/resume check PASSED.")
