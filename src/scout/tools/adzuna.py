"""Adzuna Jobs API client, normalization, deduplication, and LangChain @tool."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
import re
import threading
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from scout.config import (
    ADZUNA_BASE_URL,
    ADZUNA_MAX_ATTEMPTS,
    ADZUNA_RESULTS_PER_PAGE,
    ADZUNA_TIMEOUT_SECONDS,
    COUNTRY_CURRENCIES,
    MAX_N,
)
from scout.schemas import Posting, SalaryPeriod


class AdzunaError(Exception):
    """Base exception for Adzuna API failures."""


class AdzunaTransientError(AdzunaError):
    """Retryable error (429 rate limit, 5xx server error, timeout, or transport failure)."""


_VALID_PERIODS: set[str] = {"annual", "monthly", "weekly", "daily", "hourly", "unknown"}
_CLIENT_LOCK = threading.Lock()
_SHARED_HTTP_CLIENT: httpx.Client | None = None


def _get_shared_http_client(timeout: float) -> httpx.Client:
    global _SHARED_HTTP_CLIENT
    with _CLIENT_LOCK:
        if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed:
            _SHARED_HTTP_CLIENT = httpx.Client(
                timeout=timeout,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return _SHARED_HTTP_CLIENT


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _parse_created(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid created timestamp: {value!r}")
    normalized = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _extract_display_name(field: Any) -> str:
    if isinstance(field, dict):
        return str(field.get("display_name") or "").strip()
    if isinstance(field, str):
        return field.strip()
    return ""


def _parse_salary(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def normalize_posting(raw: dict[str, Any], country_code: str) -> Posting:
    """Convert one raw Adzuna job result dict into a validated Posting."""
    job_id = str(raw.get("id") or "").strip()
    title = str(raw.get("title") or "").strip()
    if not job_id or not title:
        raise ValueError("Posting missing required id or title.")

    salary_min = _parse_salary(raw.get("salary_min"))
    salary_max = _parse_salary(raw.get("salary_max"))
    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        salary_min, salary_max = salary_max, salary_min

    raw_period = str(raw.get("salary_period") or "annual").strip().lower()
    salary_period: SalaryPeriod = raw_period if raw_period in _VALID_PERIODS else "annual"  # type: ignore[assignment]

    currency = COUNTRY_CURRENCIES.get(country_code.strip().lower(), "USD")

    return Posting(
        id=job_id,
        title=title,
        company=_extract_display_name(raw.get("company")),
        location=_extract_display_name(raw.get("location")),
        created=_parse_created(raw.get("created")),
        description=str(raw.get("description") or "").strip(),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_period=salary_period,
        salary_is_predicted=_parse_bool(raw.get("salary_is_predicted")),
        currency=currency,
        url=str(raw.get("redirect_url") or raw.get("url") or "").strip(),
    )


def dedupe_postings(postings: list[Posting]) -> list[Posting]:
    """Deduplicate postings by ID first, then by normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    unique: list[Posting] = []

    for posting in postings:
        if posting.id in seen_ids:
            continue
        fingerprint = (
            _normalize_text(posting.title),
            _normalize_text(posting.company),
            _normalize_text(posting.location),
        )
        if fingerprint in seen_fingerprints:
            continue
        seen_ids.add(posting.id)
        seen_fingerprints.add(fingerprint)
        unique.append(posting)

    return unique


class AdzunaClient:
    """HTTP client for Adzuna job search with pagination and tenacity retries."""

    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        *,
        base_url: str = ADZUNA_BASE_URL,
        timeout: float = ADZUNA_TIMEOUT_SECONDS,
        max_attempts: int = ADZUNA_MAX_ATTEMPTS,
        http_client: httpx.Client | None = None,
        retry_wait: Any | None = None,
    ) -> None:
        self.app_id = (app_id if app_id is not None else os.getenv("ADZUNA_APP_ID", "")).strip()
        self.app_key = (app_key if app_key is not None else os.getenv("ADZUNA_APP_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._http_client = http_client
        self._retry_wait = (
            retry_wait
            if retry_wait is not None
            else wait_exponential_jitter(initial=0.5, max=4.0)
        )

    def _request_page(
        self,
        client: httpx.Client,
        country_code: str,
        page: int,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{country_code}/search/{page}"
        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=self._retry_wait,
            retry=retry_if_exception_type(AdzunaTransientError),
            reraise=True,
        )

        for attempt in retrying:
            with attempt:
                try:
                    response = client.get(url, params=params, timeout=self.timeout)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    raise AdzunaTransientError(f"Adzuna request failed: {exc}") from exc

                if response.status_code == 429 or 500 <= response.status_code < 600:
                    raise AdzunaTransientError(
                        f"Adzuna transient HTTP {response.status_code}"
                    )
                if response.status_code >= 400:
                    raise AdzunaError(
                        f"Adzuna HTTP {response.status_code}: {response.text[:200]}"
                    )

                try:
                    return response.json()
                except ValueError as exc:
                    raise AdzunaError("Adzuna returned invalid JSON.") from exc

        raise AdzunaError("Adzuna retry loop exited unexpectedly.")

    def search(
        self,
        title: str,
        where: str = "",
        country_code: str = "us",
        max_days_old: int = 30,
        target_n: int = 50,
        *,
        what_or: str | None = None,
        title_only: bool = False,
    ) -> tuple[list[Posting], int]:
        """Fetch, normalize, and dedupe up to target_n postings from Adzuna."""
        if not self.app_id or not self.app_key:
            raise AdzunaError("ADZUNA_APP_ID and ADZUNA_APP_KEY must be set.")

        cc = country_code.strip().lower()
        if len(cc) != 2:
            raise AdzunaError(f"Invalid country_code: {country_code!r}")

        capped_target = max(1, min(target_n, MAX_N))
        per_page = min(ADZUNA_RESULTS_PER_PAGE, capped_target)

        base_params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": title.strip(),
            "results_per_page": per_page,
            "max_days_old": max(1, max_days_old),
            "sort_by": "date",
        }
        if where.strip():
            base_params["where"] = where.strip()
        if what_or and what_or.strip():
            base_params["what_or"] = what_or.strip()
        if title_only:
            base_params["title_only"] = 1

        collected: list[Posting] = []
        api_total_count = 0

        use_pool = self._http_client is None
        client = self._http_client or _get_shared_http_client(self.timeout)

        # Fetch page 1 first to learn api_total_count and check if more pages exist.
        first_payload = self._request_page(client, cc, 1, base_params)
        api_total_count = int(first_payload.get("count") or 0)
        first_raw = first_payload.get("results") or []
        for item in first_raw:
            try:
                collected.append(normalize_posting(item, cc))
            except ValueError:
                continue

        if len(first_raw) >= per_page and len(collected) < capped_target:
            total_pages_needed = math.ceil(capped_target / per_page)
            if api_total_count > 0:
                total_pages_needed = min(
                    total_pages_needed,
                    math.ceil(api_total_count / per_page),
                )
            remaining_pages = list(range(2, total_pages_needed + 1))

            if remaining_pages:
                if use_pool and len(remaining_pages) > 1:
                    with ThreadPoolExecutor(max_workers=min(4, len(remaining_pages))) as pool:
                        page_payloads = list(
                            pool.map(
                                lambda pg: self._request_page(client, cc, pg, base_params),
                                remaining_pages,
                            )
                        )
                else:
                    page_payloads = [
                        self._request_page(client, cc, pg, base_params)
                        for pg in remaining_pages
                    ]

                for payload in page_payloads:
                    raw_results = payload.get("results") or []
                    if not raw_results:
                        continue
                    for item in raw_results:
                        try:
                            collected.append(normalize_posting(item, cc))
                        except ValueError:
                            continue

        deduped = dedupe_postings(collected)[:capped_target]
        return deduped, api_total_count


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    where: str = "",
    country_code: str = "us",
    max_days_old: int = 30,
    max_results: int = 50,
    what_or: str | None = None,
    title_only: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Search Adzuna job postings and return a summary plus normalized posting artifacts.

    Args:
        title: Primary job title or keywords to search (Adzuna `what` parameter).
        where: City, state/region, or empty string for country-wide search.
        country_code: Two-letter Adzuna country code (e.g., "in", "us", "gb").
        max_days_old: Only include jobs posted within this many days.
        max_results: Maximum number of normalized postings to fetch (capped at 400).
        what_or: Optional space-separated alternate keywords (Adzuna `what_or`).
        title_only: If True, restrict keyword matching to job titles.
    """
    try:
        client = AdzunaClient()
        postings, api_total_count = client.search(
            title=title,
            where=where,
            country_code=country_code,
            max_days_old=max_days_old,
            target_n=max_results,
            what_or=what_or,
            title_only=title_only,
        )
        example_titles = [p.title for p in postings[:5]]
        summary = json.dumps(
            {
                "status": "ok",
                "returned": len(postings),
                "api_total_count": api_total_count,
                "country_code": country_code.strip().lower(),
                "title": title,
                "where": where,
                "example_titles": example_titles,
            }
        )
        artifacts = [p.model_dump(mode="json") for p in postings]
        return summary, artifacts
    except Exception as exc:
        error_summary = json.dumps(
            {
                "status": "error",
                "returned": 0,
                "api_total_count": 0,
                "country_code": country_code.strip().lower(),
                "title": title,
                "where": where,
                "error": str(exc),
            }
        )
        return error_summary, []
