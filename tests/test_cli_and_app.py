"""Phase 8 tests: CLI interactive loop, verbose trace, and Streamlit UI helpers."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import httpx
from langgraph.types import Command
from tenacity import wait_none

# Ensure repo root is on sys.path so `import app` resolves cleanly under pytest.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import build_hiring_request, build_hiring_request_from_text, run_graph_step
from scout.cli import build_parser, run_scout_cli
from scout.graph import build_graph
from scout.nodes.analyse import clear_canonical_cache
from scout.schemas import HiringRequest, MarketBrief
from scout.tools.adzuna import AdzunaClient
from tests.test_edge_cases import EdgeCaseLLM, _raw_adzuna_item

_ORIG_ADZUNA_INIT = AdzunaClient.__init__


def _patch_adzuna(monkeypatch, count: int = 105) -> None:
    items = [_raw_adzuna_item(i, title=f"Data Analyst {i}") for i in range(count)]
    mock_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"count": count, "results": items})
        )
    )

    def _patched_init(self, app_id=None, app_key=None, **kwargs):
        kwargs["http_client"] = mock_http
        kwargs["retry_wait"] = wait_none()
        _ORIG_ADZUNA_INIT(self, app_id=app_id, app_key=app_key, **kwargs)

    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr("scout.tools.adzuna.AdzunaClient.__init__", _patched_init)


def test_cli_clear_request_and_verbose_trace(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    _patch_adzuna(monkeypatch, 105)
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm,
        clarity_llm=llm,
        plan_llm=llm,
        fetch_llm=llm,
        analyse_llm=llm,
        canonical_llm=llm,
        brief_llm=llm,
        output_dir=tmp_path,
    )

    printed: list[str] = []

    def fail_if_called(_prompt: str) -> str:
        raise AssertionError("input() should not be called for a fully specified request")

    req = HiringRequest(
        role="Data Analyst",
        location="Austin, TX",
        seniority="Mid-level",
        remote="hybrid",
        currency="USD",
        raw_text="Mid-level Data Analyst, Austin, TX, hybrid, USD",
    )
    final = run_scout_cli(
        req,
        graph=graph,
        verbose=True,
        input_fn=fail_if_called,
        output_fn=printed.append,
    )
    assert isinstance(final["brief"], MarketBrief)
    assert (tmp_path / "brief.json").exists()
    assert (tmp_path / "brief.md").exists()
    joined_out = "\n".join(printed)
    assert "[node] intake" in joined_out
    assert "[node] write_brief" in joined_out
    assert "# Talent Market Brief:" in joined_out


def test_cli_ambiguous_request_pauses_and_resumes_with_numbered_choices(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    _patch_adzuna(monkeypatch, 105)
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm,
        clarity_llm=llm,
        plan_llm=llm,
        fetch_llm=llm,
        analyse_llm=llm,
        canonical_llm=llm,
        brief_llm=llm,
        output_dir=tmp_path,
    )

    # Round 1 asks role, seniority, remote:
    # - role -> "1" (Software Engineer)
    # - seniority -> "2" (Mid-level)
    # - remote -> "1" (Remote)
    # Round 2 asks currency, budget (optional), company_context (optional):
    # - currency -> "1" (USD)
    # - budget -> "" (skip optional)
    # - company_context -> "Series B fintech"
    replies = iter(["1", "2", "1", "1", "", "Series B fintech"])
    printed: list[str] = []

    final = run_scout_cli(
        HiringRequest(raw_text="Engineer, Texas"),
        graph=graph,
        verbose=True,
        input_fn=lambda _prompt: next(replies),
        output_fn=printed.append,
    )
    assert final["clarify_rounds"] == 2
    assert final["request"].role == "Software Engineer"
    assert final["request"].seniority == "Mid-level"
    assert final["request"].remote == "remote"
    assert final["request"].currency == "USD"
    assert final["request"].budget is None
    assert final["request"].company_context == "Series B fintech"
    assert isinstance(final["brief"], MarketBrief)
    # intake only runs once (never re-runs on resume)
    assert sum(1 for line in printed if line == "[node] intake") == 1


def test_cli_parser_flags():
    parser = build_parser()
    args = parser.parse_args(
        [
            "Data Analyst",
            "Bangalore",
            "--seniority",
            "Senior",
            "--remote",
            "hybrid",
            "--currency",
            "INR",
            "--budget",
            "18-24 LPA",
            "--company",
            "Series B fintech",
            "--approve-plan",
            "--verbose",
        ]
    )
    assert args.query_or_role == "Data Analyst"
    assert args.location == "Bangalore"
    assert args.seniority == "Senior"
    assert args.remote == "hybrid"
    assert args.currency == "INR"
    assert args.budget == "18-24 LPA"
    assert args.company == "Series B fintech"
    assert args.approve_plan is True
    assert args.verbose is True

    text_req = build_hiring_request_from_text("  Senior Data Analyst in Bangalore, hybrid, INR  ")
    assert text_req.raw_text == "Senior Data Analyst in Bangalore, hybrid, INR"
    assert text_req.role == ""


def test_app_helpers_pause_resume_without_re_running_intake(monkeypatch, tmp_path: Path):
    clear_canonical_cache()
    _patch_adzuna(monkeypatch, 105)
    llm = EdgeCaseLLM()
    graph = build_graph(
        intake_llm=llm,
        clarity_llm=llm,
        plan_llm=llm,
        fetch_llm=llm,
        analyse_llm=llm,
        canonical_llm=llm,
        brief_llm=llm,
        output_dir=tmp_path,
        enable_plan_approval=True,
    )

    req = build_hiring_request("Engineer", "Texas")
    assert req.raw_text == "Engineer, Texas"
    tid = "ui-test-1"

    phase1, payload1, nodes1, _ = run_graph_step(graph, {"request": req}, tid)
    assert phase1 == "paused"
    assert "questions" in payload1
    assert nodes1 == ["intake", "assess_clarity"]

    # Round 1 clarify -> pauses again for currency
    phase2, payload2, nodes2, _ = run_graph_step(
        graph,
        Command(resume={"role": "software", "seniority": "Mid-level", "remote": "remote"}),
        tid,
    )
    assert phase2 == "paused"
    assert "questions" in payload2
    assert "intake" not in nodes2

    # Round 2 currency -> pauses at approve_plan
    phase3, payload3, nodes3, _ = run_graph_step(
        graph,
        Command(resume={"currency": "USD"}),
        tid,
    )
    assert phase3 == "paused"
    assert "plan" in payload3
    assert "intake" not in nodes3

    # Approve/edit plan -> finishes
    phase4, payload4, nodes4, final_state = run_graph_step(
        graph,
        Command(resume={"title_variants": ["Data Analyst"]}),
        tid,
    )
    assert phase4 == "done"
    assert payload4 is None
    assert "intake" not in nodes4
    assert isinstance(final_state["brief"], MarketBrief)
    assert final_state["plan"].title_variants == ["Data Analyst"]


def test_streamlit_app_renders_form_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py")).run(timeout=15)
    assert not at.exception
    assert [t.value for t in at.title] == ["Talent Market Scout Agent"]
    assert len(at.text_area) == 1
    assert any(b.label == "Run" for b in at.button)
