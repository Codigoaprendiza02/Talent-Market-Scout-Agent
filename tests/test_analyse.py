"""Phase 5 tests: parallel Send skill extraction, resilience, canonicalization, 120/300-posting runs."""

from datetime import datetime, timedelta, timezone
import json
from typing import Any

from langgraph.graph import END, START, StateGraph
import pytest

from scout.config import BATCH_SIZE
from scout.nodes.analyse import (
    analyse_batch,
    clear_canonical_cache,
    dispatch_batches,
    fan_out_batches,
    merge_analysis,
)
from scout.schemas import (
    BatchResult,
    HiringRequest,
    Posting,
    PostingSkills,
    ScoutState,
    SkillAlias,
    SkillCanonicalization,
)
from scout.stats import assemble_market_stats


def _make_postings(n: int, *, ref_time: datetime) -> list[Posting]:
    postings: list[Posting] = []
    for idx in range(n):
        is_recent = idx % 2 == 0
        created = ref_time - timedelta(days=5 if is_recent else 20)
        # Deterministic mixed salaries: 1 in 3 has disclosed salary, 1 in 6 predicted
        if idx % 6 == 0:
            sal_min, sal_max, pred = 100000.0, 120000.0, True
        elif idx % 3 == 0:
            base = 60000.0 + (idx % 5) * 10000.0
            sal_min, sal_max, pred = base, base, False
        else:
            sal_min, sal_max, pred = None, None, False

        postings.append(
            Posting(
                id=f"job-{idx}",
                title="Data Analyst",
                company=f"Employer {idx % 8}",
                location="Bangalore, India",
                created=created,
                description=f"Looking for SQL, Postgres, and PowerBI experience. {'x' * 700}",
                salary_min=sal_min,
                salary_max=sal_max,
                salary_period="annual",
                salary_is_predicted=pred,
                currency="USD",
                url=f"https://example.com/{idx}",
            )
        )
    return postings


class FakeAnalysisLLM:
    """Fake LLM tracking batch invocations, snippet truncation, and long-tail canonicalization."""

    def __init__(self, *, fail_batch_index: int | None = None) -> None:
        self.batch_calls = 0
        self.canonical_calls = 0
        self.max_desc_len = 0
        self.fail_batch_index = fail_batch_index

    def __call__(self, messages: list[Any], schema: type[Any]) -> Any:
        if schema is BatchResult:
            self.batch_calls += 1
            items = json.loads(str(messages[1].content))
            for item in items:
                self.max_desc_len = max(self.max_desc_len, len(item["description"]))
            if self.fail_batch_index is not None and (self.batch_calls - 1) == self.fail_batch_index:
                raise RuntimeError("simulated malformed batch output")

            return BatchResult(
                items=[
                    PostingSkills(
                        posting_id=item["posting_id"],
                        skills=["SQL", "Postgres", "PowerBI", "Custom Looker Suite"],
                    )
                    for item in items
                ]
            )

        if schema is SkillCanonicalization:
            self.canonical_calls += 1
            payload = json.loads(str(messages[1].content))
            aliases = []
            for s in payload["skills"]:
                if s == "custom looker suite":
                    aliases.append(SkillAlias(raw="custom looker suite", canonical="looker"))
            return SkillCanonicalization(aliases=aliases)

        raise ValueError(f"Unexpected schema: {schema}")


def _build_analysis_subgraph(
    analyse_llm: Any,
    canonical_llm: Any,
    *,
    fallback_llm: Any | None = None,
    as_of: datetime | None = None,
):
    builder = StateGraph(ScoutState)
    builder.add_node("dispatch_batches", dispatch_batches)
    builder.add_node(
        "analyse_batch",
        lambda b: analyse_batch(b, llm=analyse_llm, fallback_llm=fallback_llm),
    )
    builder.add_node(
        "merge_analysis",
        lambda s: merge_analysis(s, llm=canonical_llm, fallback_llm=fallback_llm, as_of=as_of),
    )
    builder.add_edge(START, "dispatch_batches")
    builder.add_conditional_edges(
        "dispatch_batches",
        fan_out_batches,
        ["analyse_batch", "merge_analysis"],
    )
    builder.add_edge("analyse_batch", "merge_analysis")
    builder.add_edge("merge_analysis", END)
    return builder.compile()


def test_120_posting_fixture_exact_stats_and_snippet_truncation():
    clear_canonical_cache()
    ref = datetime(2026, 12, 15, tzinfo=timezone.utc)
    postings = _make_postings(120, ref_time=ref)
    fake = FakeAnalysisLLM()
    graph = _build_analysis_subgraph(fake, fake, as_of=ref)

    out = graph.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", currency="USD"),
            "postings": postings,
            "api_total_count": 350,
        }
    )

    assert fake.batch_calls == 3  # 120 / 50 -> 3 batches
    assert fake.max_desc_len <= 600
    assert fake.canonical_calls == 1
    assert sum(len(b.items) for b in out["batch_results"]) == 120

    stats = out["stats"]
    assert stats.demand.n_relevant == 120
    assert stats.demand.api_total == 350
    assert stats.demand.pct_last_14d == pytest.approx(50.0)
    assert stats.comp.n_predicted_excluded == 20
    assert stats.comp.n_disclosed == 20
    assert stats.comp.disclosure_rate == pytest.approx(20 / 120, abs=1e-4)
    assert stats.comp.median is not None

    skill_map = {s.name: s for s in stats.skills}
    assert skill_map["sql"].count == 120
    assert skill_map["postgresql"].count == 120
    assert skill_map["power bi"].count == 120
    assert skill_map["looker"].count == 120
    assert all(s.share <= 1.0 for s in stats.skills)
    assert any("snippets" in flag for flag in stats.quality_flags)

    # Second run reuses canonical cache (0 extra canonical LLM calls)
    out2 = graph.invoke(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", currency="USD"),
            "postings": postings,
            "api_total_count": 350,
        }
    )
    assert fake.canonical_calls == 1
    assert out2["stats"] == stats


def test_300_posting_run_invokes_6_batches_and_matches_serial():
    clear_canonical_cache()
    ref = datetime(2026, 12, 15, tzinfo=timezone.utc)
    postings = _make_postings(300, ref_time=ref)
    fake = FakeAnalysisLLM()
    graph = _build_analysis_subgraph(fake, fake, as_of=ref)

    nodes_ran: list[str] = []
    final_state: dict[str, Any] = {}
    for update in graph.stream(
        {
            "request": HiringRequest(role="Data Analyst", location="Bangalore", currency="USD"),
            "postings": postings,
            "api_total_count": 500,
        },
        stream_mode="updates",
    ):
        for node_name, node_val in update.items():
            nodes_ran.append(node_name)
            if isinstance(node_val, dict):
                final_state.update(node_val)

    assert nodes_ran.count("analyse_batch") == 300 // BATCH_SIZE == 6
    assert fake.batch_calls == 6

    stats_parallel = final_state["stats"]
    # Compare with direct serial computation
    serial_batch = BatchResult(
        items=[
            PostingSkills(
                posting_id=p.id,
                skills=["SQL", "Postgres", "PowerBI", "Custom Looker Suite"],
            )
            for p in postings
        ]
    )
    serial_stats, _ = assemble_market_stats(
        postings,
        500,
        [serial_batch],
        target_currency="USD",
        custom_aliases={"custom looker suite": "looker"},
        as_of=ref,
    )
    assert stats_parallel == serial_stats


def test_batch_failure_uses_fallback_and_skips_bad_batch_without_crashing():
    clear_canonical_cache()
    ref = datetime(2026, 12, 15, tzinfo=timezone.utc)
    postings = _make_postings(120, ref_time=ref)

    # Batch 1 fails on primary AND fallback -> skipped cleanly; batches 0 & 2 succeed
    def always_fail(messages, schema):
        raise RuntimeError("broken json")

    fake_primary = FakeAnalysisLLM(fail_batch_index=1)
    # Note: max_retries=1 causes 2 attempts on primary before fallback; use direct analyse_batch
    res_fail = analyse_batch(
        {"batch": postings[50:100], "batch_index": 1},
        llm=always_fail,
        fallback_llm=always_fail,
    )
    assert res_fail["batch_results"] == []
    assert any("skipped skill extraction batch 2" in n for n in res_fail["run_notes"])

    # Fallback recovers when primary fails
    fake_fallback = FakeAnalysisLLM()
    res_recovered = analyse_batch(
        {"batch": postings[:10], "batch_index": 0},
        llm=always_fail,
        fallback_llm=fake_fallback,
    )
    assert len(res_recovered["batch_results"]) == 1
    assert len(res_recovered["batch_results"][0].items) == 10
