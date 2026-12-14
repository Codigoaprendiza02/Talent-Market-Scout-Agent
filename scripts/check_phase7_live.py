"""Phase 7 live check: runs 3 unusual inputs with real keys and asserts no traceback."""

import sys

from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import HiringRequest


def run_case(graph, tid: str, raw_text: str, replies: list[str]) -> None:
    print(f"\n=== Live Edge Case: {raw_text!r} ===")
    cfg = {"configurable": {"thread_id": tid}}
    out = graph.invoke({"request": HiringRequest(raw_text=raw_text)}, config=cfg)
    idx = 0
    while "__interrupt__" in out:
        payload = out["__interrupt__"][0].value
        print(f"  Pause round {payload['round']}: {[q['slot'] for q in payload['questions']]}")
        reply = replies[idx] if idx < len(replies) else "no preference"
        out = graph.invoke(Command(resume=reply), config=cfg)
        idx += 1
    print("  Summary:", out["brief"].summary)
    print("  Warnings:", out["brief"].run_notes.warnings[:3])


def main() -> int:
    graph = build_graph(enable_plan_approval=False)
    run_case(graph, "p7-live-1", "Engineer, Texas", ["software, mid-level, remote", "USD"])
    run_case(graph, "p7-live-2", "Data Analyst, Munchen", ["Munich, Germany, mid-level, hybrid", "EUR"])
    run_case(graph, "p7-live-3", "asdf", ["asdf", "asdf", "asdf", "asdf", "asdf", "asdf"])
    print("\nPhase 7 live unusual-inputs check PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
