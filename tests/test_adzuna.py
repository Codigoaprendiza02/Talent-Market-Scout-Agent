"""Unit tests for AdzunaClient, normalization, deduplication, and search_jobs tool."""

from datetime import datetime
import json
from pathlib import Path

import httpx
from langchain_core.messages import ToolMessage
import pytest
from tenacity import wait_none

from scout.schemas import Posting
from scout.tools.adzuna import (
    AdzunaClient,
    AdzunaTransientError,
    dedupe_postings,
    normalize_posting,
    search_jobs,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adzuna_data_analyst_bangalore.json"


def _load_bangalore_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_normalize_fixture_postings():
    payload = _load_bangalore_fixture()
    raw_results = payload["results"]
    assert len(raw_results) == 50

    postings = [normalize_posting(item, "in") for item in raw_results]
    assert len(postings) == 50
    for p in postings:
        assert isinstance(p, Posting)
        assert isinstance(p.created, datetime)
        assert isinstance(p.salary_is_predicted, bool)
        assert p.currency == "INR"
        assert p.id


def test_client_with_fixture_returns_50_unique_postings():
    payload = _load_bangalore_fixture()

    def handler(request: httpx.Request) -> httpx.Response:
        assert "/v1/api/jobs/in/search/1" in str(request.url)
        return httpx.Response(200, json=payload)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AdzunaClient(
        app_id="test-id",
        app_key="test-key",
        http_client=http_client,
        retry_wait=wait_none(),
    )
    postings, api_total = client.search(
        title="data analyst",
        where="Bangalore",
        country_code="in",
        target_n=50,
    )
    assert api_total == payload["count"]
    assert len(postings) <= 50
    assert len({p.id for p in postings}) == len(postings)


def test_dedupe_postings_by_id_and_fingerprint():
    base = {
        "title": "Senior Data Analyst!",
        "company": {"display_name": "Acme Corp"},
        "location": {"display_name": "Bangalore, Karnataka"},
        "created": "2026-12-10T10:00:00Z",
        "description": "SQL and Python",
        "salary_is_predicted": "0",
    }
    p1 = normalize_posting({**base, "id": "100"}, "in")
    p2_same_id = normalize_posting({**base, "id": "100", "title": "Different"}, "in")
    p3_repost = normalize_posting(
        {
            **base,
            "id": "101",
            "title": "senior data analyst",
            "company": {"display_name": "Acme  Corp."},
        },
        "in",
    )
    p4_distinct = normalize_posting(
        {
            **base,
            "id": "102",
            "company": {"display_name": "Beta Inc"},
        },
        "in",
    )

    deduped = dedupe_postings([p1, p2_same_id, p3_repost, p4_distinct])
    assert [p.id for p in deduped] == ["100", "102"]


def test_pagination_collects_multiple_pages():
    def make_item(idx: int) -> dict:
        return {
            "id": f"id-{idx}",
            "title": f"Data Analyst {idx}",
            "company": {"display_name": f"Company {idx}"},
            "location": {"display_name": "Bangalore"},
            "created": "2026-12-10T10:00:00Z",
            "description": "Analytics role",
            "salary_is_predicted": "0",
        }

    pages_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        pages_seen.append(path)
        if path.endswith("/search/1"):
            return httpx.Response(200, json={"count": 120, "results": [make_item(i) for i in range(50)]})
        if path.endswith("/search/2"):
            return httpx.Response(200, json={"count": 120, "results": [make_item(i) for i in range(50, 100)]})
        return httpx.Response(200, json={"count": 120, "results": []})

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_wait=wait_none(),
    )
    postings, api_total = client.search("data analyst", "Bangalore", "in", target_n=75)
    assert api_total == 120
    assert len(postings) == 75
    assert len(pages_seen) == 2


def test_junk_query_returns_empty_list_cleanly(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 0, "results": []})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(
        "scout.tools.adzuna.AdzunaClient.__init__",
        _patched_init_factory(mock_http),
    )

    msg = search_jobs.invoke(
        {
            "name": "search_jobs",
            "args": {"title": "zzzxxqq", "where": "Nowhere", "country_code": "in"},
            "id": "call-junk",
            "type": "tool_call",
        }
    )
    assert isinstance(msg, ToolMessage)
    summary = json.loads(msg.content)
    assert summary["status"] == "ok"
    assert summary["returned"] == 0
    assert summary["api_total_count"] == 0
    assert msg.artifact == []


def test_429_retries_three_times_then_tool_returns_error_summary(monkeypatch):
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(429, text="rate limited")

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))

    # Direct client raises after 3 attempts
    client = AdzunaClient(
        app_id="id",
        app_key="key",
        http_client=mock_http,
        retry_wait=wait_none(),
    )
    with pytest.raises(AdzunaTransientError):
        client.search("data analyst", "Bangalore", "in")
    assert attempts["count"] == 3

    # Tool wrapper catches and returns structured error summary + []
    attempts["count"] = 0
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(
        "scout.tools.adzuna.AdzunaClient.__init__",
        _patched_init_factory(mock_http),
    )
    msg = search_jobs.invoke(
        {
            "name": "search_jobs",
            "args": {"title": "data analyst", "where": "Bangalore", "country_code": "in"},
            "id": "call-429",
            "type": "tool_call",
        }
    )
    assert attempts["count"] == 3
    summary = json.loads(msg.content)
    assert summary["status"] == "error"
    assert "429" in summary["error"]
    assert msg.artifact == []


def test_timeout_retries_three_times_then_returns_error_summary(monkeypatch):
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "key")
    monkeypatch.setattr(
        "scout.tools.adzuna.AdzunaClient.__init__",
        _patched_init_factory(mock_http),
    )

    msg = search_jobs.invoke(
        {
            "name": "search_jobs",
            "args": {"title": "data analyst", "where": "Bangalore", "country_code": "in"},
            "id": "call-timeout",
            "type": "tool_call",
        }
    )
    assert attempts["count"] == 3
    summary = json.loads(msg.content)
    assert summary["status"] == "error"
    assert "timed out" in summary["error"]
    assert msg.artifact == []


def test_transient_failures_recover_before_max_attempts():
    attempts = {"count": 0}
    payload = _load_bangalore_fixture()

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 3:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json=payload)

    client = AdzunaClient(
        app_id="id",
        app_key="key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_wait=wait_none(),
    )
    postings, api_total = client.search("data analyst", "Bangalore", "in", target_n=50)
    assert attempts["count"] == 3
    assert api_total == payload["count"]
    assert len(postings) > 0


def test_401_does_not_retry():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(401, text="unauthorized")

    client = AdzunaClient(
        app_id="bad",
        app_key="bad",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        retry_wait=wait_none(),
    )
    with pytest.raises(Exception, match="401"):
        client.search("data analyst", "Bangalore", "in")
    assert attempts["count"] == 1


def _patched_init_factory(mock_http: httpx.Client):
    orig_init = AdzunaClient.__init__

    def _init(self, app_id=None, app_key=None, **kwargs):
        kwargs["http_client"] = mock_http
        kwargs["retry_wait"] = wait_none()
        orig_init(self, app_id=app_id, app_key=app_key, **kwargs)

    return _init
