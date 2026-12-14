"""Phase 2 live check: runs search_jobs standalone for normal, niche, and junk queries."""

import json
import sys

from scout.schemas import Posting
from scout.tools.adzuna import search_jobs


def run_query(label: str, title: str, where: str, country_code: str, max_results: int = 60) -> tuple[dict, list[Posting]]:
    msg = search_jobs.invoke(
        {
            "name": "search_jobs",
            "args": {
                "title": title,
                "where": where,
                "country_code": country_code,
                "max_days_old": 30,
                "max_results": max_results,
            },
            "id": f"live-{label}",
            "type": "tool_call",
        }
    )
    summary = json.loads(msg.content)
    postings = [Posting.model_validate(item) for item in msg.artifact]
    unique_ids = len({p.id for p in postings})
    print(
        f"[{label}] status={summary['status']} returned={len(postings)} "
        f"unique_ids={unique_ids} api_total={summary.get('api_total_count')} "
        f"examples={summary.get('example_titles', [])[:3]}"
    )
    assert summary["status"] == "ok", f"{label} failed: {summary}"
    assert unique_ids == len(postings), f"{label} had duplicate IDs"
    return summary, postings


def main() -> int:
    _, normal_postings = run_query("normal", "data analyst", "Bangalore", "in", max_results=60)
    assert len(normal_postings) >= 50, f"Expected >= 50 postings, got {len(normal_postings)}"

    run_query("niche", "quantum firmware engineer", "Mysore", "in", max_results=50)

    _, junk_postings = run_query("junk", "zzzxxqq", "Bangalore", "in", max_results=50)
    assert junk_postings == [], f"Expected empty junk list, got {len(junk_postings)}"

    print("All Phase 2 live Adzuna checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
