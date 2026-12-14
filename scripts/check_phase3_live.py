"""Optional Phase 3 live check using the real configured Gemini LLM."""

import sys

from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import HiringRequest


def main() -> int:
    graph = build_graph()
    print("=== Graph Mermaid ===")
    print(graph.get_graph().draw_mermaid())

    print("\n=== Fully Specified Request: 'Senior Data Analyst, Bangalore, hybrid, INR' ===")
    cfg1 = {"configurable": {"thread_id": "live-full-1"}}
    res1 = graph.invoke(
        {"request": HiringRequest(raw_text="Senior Data Analyst, Bangalore, hybrid, INR")},
        config=cfg1,
    )
    assert "__interrupt__" not in res1, f"Unexpected interrupt: {res1}"
    print("Resolved request:", res1["request"].model_dump())

    print("\n=== Partial Request: 'Engineer, Texas' (multi-round QA until all details collected) ===")
    cfg2 = {"configurable": {"thread_id": "live-ambig-1"}}
    out = graph.invoke({"request": HiringRequest(raw_text="Engineer, Texas")}, config=cfg2)
    assert "__interrupt__" in out, "Expected interrupt for Engineer, Texas"

    scripted_replies = [
        "software, mid-level, remote",
        "USD",
    ]
    idx = 0
    while "__interrupt__" in out:
        payload = out["__interrupt__"][0].value
        print(f"Round {payload['round']} questions:", payload["questions"])
        reply = scripted_replies[idx] if idx < len(scripted_replies) else "no preference"
        print(f"Resuming with: {reply!r}")
        out = graph.invoke(Command(resume=reply), config=cfg2)
        idx += 1

    print("Resolved request:", out["request"].model_dump())
    print("QA log:", [qa.model_dump() for qa in out["qa_log"]])
    print("Run notes:", out.get("run_notes", []))
    print("\nPhase 3 live check PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
