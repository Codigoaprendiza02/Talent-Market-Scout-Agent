"""Command-line interface for Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable
import uuid

from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import HiringRequest

_OPTIONAL_SLOTS = {"budget", "company_context"}


def _prompt_clarify_answers(
    payload: dict[str, Any],
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, str]:
    round_num = payload.get("round", 1)
    questions = payload.get("questions") or []
    output_fn(f"\n--- Clarification Round {round_num} ---")
    answers: dict[str, str] = {}

    for idx, q in enumerate(questions, start=1):
        slot = str(q["slot"])
        text = str(q["text"])
        options = list(q.get("options") or [])
        tail_choice = "Skip / Not specified" if slot in _OPTIONAL_SLOTS else "No preference"
        choices = [*options, "Other", tail_choice]

        output_fn(f"\n[{idx}/{len(questions)}] ({slot}) {text}")
        for opt_idx, opt in enumerate(choices, start=1):
            output_fn(f"  {opt_idx}. {opt}")

        raw = input_fn("Choose an option number or type your answer: ").strip()
        if not raw and slot in _OPTIONAL_SLOTS:
            raw = "no preference"
        elif raw.isdigit():
            chosen_idx = int(raw) - 1
            if 0 <= chosen_idx < len(choices):
                chosen = choices[chosen_idx]
                if chosen == "Other":
                    raw = input_fn(f"Enter custom value for {slot}: ").strip()
                elif chosen in ("No preference", "Skip / Not specified"):
                    raw = "no preference"
                else:
                    raw = chosen
        answers[slot] = raw
    return answers


def _prompt_plan_approval(
    payload: dict[str, Any],
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> Any:
    plan = payload.get("plan") or {}
    output_fn("\n--- Search Plan Approval ---")
    output_fn(json.dumps(plan, indent=2))
    choice = input_fn("Approve this search plan? [Y/n or paste JSON overrides]: ").strip()
    if not choice or choice.lower() in {"y", "yes"}:
        return True
    if choice.startswith("{"):
        try:
            return json.loads(choice)
        except json.JSONDecodeError:
            output_fn("Invalid JSON; proceeding with original plan.")
            return True
    if choice.lower() in {"n", "no"}:
        variants = input_fn("Enter comma-separated title variants (blank to keep): ").strip()
        where = input_fn("Enter 'where' location (blank to keep): ").strip()
        updates: dict[str, Any] = {}
        if variants:
            updates["title_variants"] = [v.strip() for v in variants.split(",") if v.strip()]
        if where:
            updates["where"] = where
        return updates or True
    return True


def run_scout_cli(
    request: HiringRequest,
    *,
    graph: Any | None = None,
    enable_plan_approval: bool = False,
    verbose: bool = False,
    output_dir: Path | None = None,
    thread_id: str | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute the Talent Market Scout graph interactively in the terminal."""
    compiled = graph or build_graph(
        enable_plan_approval=enable_plan_approval,
        output_dir=output_dir,
    )
    tid = thread_id or f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": tid}}

    stream_input: Any = {"request": request}
    while True:
        interrupt_payload: dict[str, Any] | None = None
        for update in compiled.stream(stream_input, config=config, stream_mode="updates"):
            if "__interrupt__" in update:
                interrupt_obj = update["__interrupt__"][0]
                interrupt_payload = getattr(interrupt_obj, "value", interrupt_obj)
                break
            if verbose:
                for node_name, node_val in update.items():
                    output_fn(f"[node] {node_name}")
                    if node_name == "tools" and isinstance(node_val, dict):
                        for msg in node_val.get("messages", []):
                            output_fn(f"  [tool] {getattr(msg, 'content', '')}")
                    elif isinstance(node_val, dict) and node_val.get("run_notes"):
                        for note in node_val["run_notes"]:
                            output_fn(f"  [note] {note}")

        if interrupt_payload is None:
            break

        if "questions" in interrupt_payload:
            resume_val = _prompt_clarify_answers(
                interrupt_payload, input_fn=input_fn, output_fn=output_fn
            )
        elif "plan" in interrupt_payload:
            resume_val = _prompt_plan_approval(
                interrupt_payload, input_fn=input_fn, output_fn=output_fn
            )
        else:
            resume_val = input_fn(f"Input required ({interrupt_payload}): ").strip()

        stream_input = Command(resume=resume_val)

    final_state = dict(compiled.get_state(config).values)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        qa_entries = [
            qa.model_dump() if hasattr(qa, "model_dump") else qa
            for qa in (final_state.get("qa_log") or [])
        ]
        (output_dir / "questions.json").write_text(
            json.dumps(qa_entries, indent=2),
            encoding="utf-8",
        )
    md = final_state.get("brief_markdown", "")
    if md:
        output_fn("\n" + md)
    return final_state


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scout.cli",
        description="Run the Talent Market Scout Agent from free-text or structured arguments.",
    )
    parser.add_argument(
        "query_or_role",
        nargs="?",
        default="",
        help="Free-text hiring request (e.g. 'Senior Data Analyst in Bangalore, hybrid, INR') or role",
    )
    parser.add_argument("location", nargs="?", default="", help="Optional location when passing role + location")
    parser.add_argument("--raw", default="", help="Explicit free-text hiring request")
    parser.add_argument("--seniority", default=None, help="Optional seniority level")
    parser.add_argument(
        "--remote",
        choices=["remote", "onsite", "hybrid"],
        default=None,
        help="Optional work mode",
    )
    parser.add_argument("--currency", default=None, help="Optional 3-letter reporting currency")
    parser.add_argument("--budget", default=None, help="Optional target budget for personalization")
    parser.add_argument("--company", default=None, help="Optional company description for personalization")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Pause after planning to review/edit the SearchPlan",
    )
    parser.add_argument("--verbose", action="store_true", help="Print node and tool trace")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output folder")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_arg = args.raw.strip()
    if raw_arg:
        req = HiringRequest(
            role="",
            location=args.location,
            seniority=args.seniority,
            remote=args.remote,
            currency=args.currency,
            budget=args.budget,
            company_context=args.company,
            raw_text=raw_arg,
        )
    elif args.query_or_role.strip() and not args.location.strip():
        # Single positional argument is treated as natural-language free text for intake().
        req = HiringRequest(
            seniority=args.seniority,
            remote=args.remote,
            currency=args.currency,
            budget=args.budget,
            company_context=args.company,
            raw_text=args.query_or_role.strip(),
        )
    else:
        parts = [p for p in (args.query_or_role.strip(), args.location.strip()) if p]
        req = HiringRequest(
            role=args.query_or_role,
            location=args.location,
            seniority=args.seniority,
            remote=args.remote,
            currency=args.currency,
            budget=args.budget,
            company_context=args.company,
            raw_text=", ".join(parts),
        )

    run_scout_cli(
        req,
        enable_plan_approval=args.approve_plan,
        verbose=args.verbose,
        output_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
