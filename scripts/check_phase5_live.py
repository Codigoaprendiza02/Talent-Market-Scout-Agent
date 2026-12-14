"""Optional Phase 5 live check using real Gemini + real Adzuna API."""

import sys

from scout.graph import build_graph
from scout.schemas import HiringRequest


def main() -> int:
    graph = build_graph(enable_plan_approval=False)
    cfg = {"configurable": {"thread_id": "phase5-live-1"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore, India",
        seniority="Mid-level",
        remote="hybrid",
        currency="INR",
        raw_text="Mid-level Data Analyst, Bangalore, hybrid, INR",
    )

    analyse_count = 0
    for update in graph.stream({"request": req}, config=cfg, stream_mode="updates"):
        for node in update:
            if node == "analyse_batch":
                analyse_count += 1
        print("Node update:", list(update.keys()))

    final = graph.get_state(cfg).values
    stats = final["stats"]
    print("\n=== MarketStats Summary ===")
    print("analyse_batch invocations:", analyse_count)
    print("Demand:", stats.demand.model_dump())
    print("Comp:", stats.comp.model_dump())
    print("Top 10 Skills:", [s.model_dump() for s in stats.skills[:10]])
    print("Quality flags:", stats.quality_flags)
    print("Outlook signals:", stats.outlook_signals.model_dump())
    print("Run notes:", final.get("run_notes", []))

    assert stats.demand.n_relevant >= 30
    assert all(0.0 <= s.share <= 1.0 for s in stats.skills)
    print("\nPhase 5 live check PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
