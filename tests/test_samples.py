"""Offline contract checks for generated Phase 9 sample outputs and docs."""

import json
from pathlib import Path

import pytest

from scout.schemas import MarketBrief

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"

REQUIRED_SECTIONS = (
    "## Summary",
    "## Insights",
    "## Recommendations",
    "## Hiring outlook",
    "## Run notes",
)


@pytest.mark.parametrize(
    "sample_name",
    ["clear_data_analyst_bangalore", "ambiguous_engineer_texas"],
)
def test_sample_bundle_valid(sample_name: str) -> None:
    sample_dir = SAMPLES_DIR / sample_name
    brief_json_path = sample_dir / "brief.json"
    brief_md_path = sample_dir / "brief.md"
    questions_path = sample_dir / "questions.json"

    assert brief_json_path.is_file()
    assert brief_md_path.is_file()
    assert questions_path.is_file()

    brief = MarketBrief.model_validate_json(brief_json_path.read_text(encoding="utf-8"))
    assert brief.run_notes.postings_analysed > 0

    md_text = brief_md_path.read_text(encoding="utf-8")
    for heading in REQUIRED_SECTIONS:
        assert heading in md_text


def test_sample_questions_transcripts() -> None:
    clear_q = json.loads(
        (SAMPLES_DIR / "clear_data_analyst_bangalore" / "questions.json").read_text(encoding="utf-8")
    )
    assert clear_q == []

    ambig_q = json.loads(
        (SAMPLES_DIR / "ambiguous_engineer_texas" / "questions.json").read_text(encoding="utf-8")
    )
    assert isinstance(ambig_q, list)
    assert len(ambig_q) >= 1
    for item in ambig_q:
        assert {"slot", "question", "answer", "round"}.issubset(item.keys())


def test_phase9_docs_exist() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    writeup = (ROOT / "WRITEUP.md").read_text(encoding="utf-8")

    assert "```mermaid" in readme
    assert "scout.cli" in readme
    assert "streamlit" in readme.lower()

    for section in ("## Architecture", "## Human-in-the-Loop", "## Failure Modes", "## What's Next"):
        assert section in writeup
