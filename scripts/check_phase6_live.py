"""Optional Phase 6 live check: full pipeline -> validated MarketBrief + outputs/<ts>/."""

import sys

from scout.graph import build_graph
from scout.schemas import HiringRequest, MarketBrief


def main() -> int:
    graph = build_graph(enable_plan_approval=False)
    cfg = {"configurable": {"thread_id": "phase6-live-1"}}
    req = HiringRequest(
        role="Data Analyst",
        location="Bangalore, India",
        seniority="Mid-level",
        remote="hybrid",
        currency="INR",
        raw_text="Mid-level Data Analyst, Bangalore, hybrid, INR",
    )

    for update in graph.stream({"request": req}, config=cfg, stream_mode="updates"):
        print("Node update:", list(update.keys()))

    final = graph.get_state(cfg).values
    brief: MarketBrief = final["brief"]
    md: str = final["brief_markdown"]

    print("\n=== Rendered MarketBrief Markdown ===\n")
    print(md)

    for heading in (
        "## Summary",
        "## Insights",
        "## Recommendations",
        "## Hiring outlook",
        "## Run notes",
    ):
        assert heading in md, f"Missing heading {heading}"

    valid_ids = {p.id for p in final["postings"]}
    for ins in brief.insights:
        assert ins.n_postings <= brief.run_notes.postings_analysed
        assert all(eid in valid_ids for eid in ins.evidence_ids)

    print("Phase 6 live check PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
