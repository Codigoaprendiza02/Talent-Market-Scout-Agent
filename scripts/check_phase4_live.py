"""Optional Phase 4 live check using real Gemini + real Adzuna API."""

import sys

from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import HiringRequest


def main() -> int:
    graph = build_graph(enable_plan_approval=False)
    print("=== Phase 4 Graph Mermaid ===")
    print(graph.get_graph().draw_mermaid())

    cfg = {"configurable": {"thread_id": "phase4-live-1"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore, India",
        seniority="Mid-level",
        remote="hybrid",
        currency="INR",
        raw_text="Mid-level Data Analyst, Bangalore, hybrid, INR",
    )

    nodes: list[str] = []
    for update in graph.stream({"request": req}, config=cfg, stream_mode="updates"):
        nodes.extend(update.keys())
        print("Node update:", list(update.keys()))

    final = graph.get_state(cfg).values
    assert "__interrupt__" not in final
    print("Plan:", final["plan"].model_dump())
    print("Postings collected (relevant + deduped):", len(final["postings"]))
    print("API total count:", final["api_total_count"])
    print("Retries used:", final["retries"])
    print("Sample titles:", [p.title for p in final["postings"][:5]])
    print("Run notes:", final.get("run_notes", []))
    assert len(final["postings"]) >= 30
    print("\nPhase 4 live check PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
