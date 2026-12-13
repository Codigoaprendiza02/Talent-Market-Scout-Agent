"""Phase 0 live smoke check: verifies .env loading, one LLM reply, and Adzuna API access."""

import os
import sys

import httpx
from langchain.chat_models import init_chat_model

from scout.config import (
    ADZUNA_BASE_URL,
    ADZUNA_TIMEOUT_SECONDS,
    EXTRACTION_MODEL,
)


def check_llm() -> bool:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        print("[SKIP/FAIL] GOOGLE_API_KEY is not set in .env or environment.")
        return False

    print(f"Testing LLM ({EXTRACTION_MODEL})...")
    model = init_chat_model(EXTRACTION_MODEL)
    response = model.invoke("Reply with the exact words: Phase 0 LLM OK")
    print(f"LLM reply: {response.content!r}")
    return True


def check_adzuna(country: str = "in", what: str = "data analyst", where: str = "bangalore") -> bool:
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        print("[SKIP/FAIL] ADZUNA_APP_ID or ADZUNA_APP_KEY is not set in .env or environment.")
        return False

    url = f"{ADZUNA_BASE_URL}/{country}/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "results_per_page": 3,
    }
    print(f"Testing Adzuna ({country}: what={what!r}, where={where!r})...")
    resp = httpx.get(url, params=params, timeout=ADZUNA_TIMEOUT_SECONDS)
    print(f"Adzuna HTTP status ({country}): {resp.status_code}")
    resp.raise_for_status()
    data = resp.json()
    print(f"Adzuna ({country}) total count={data.get('count')}, sample results={len(data.get('results', []))}")
    return True


def main() -> int:
    llm_ok = check_llm()
    in_ok = check_adzuna("in", "data analyst", "bangalore")
    us_ok = check_adzuna("us", "software engineer", "texas")
    if llm_ok and in_ok and us_ok:
        print("All Phase 0 smoke checks PASSED.")
        return 0
    print("One or more Phase 0 smoke checks failed or were skipped due to missing .env keys.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
