# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request (e.g., `"Data Analyst, Bangalore"`) into an evidence-backed talent market brief using the Adzuna Jobs API and structured LLM synthesis.

## Setup (Phase 0)

1. **Create and activate the Python 3.11 virtual environment** (already created in `.venv/` if set up locally):
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

2. **Configure secrets**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in `.env`. Never commit `.env`.

3. **Verify Phase 0 checks**:
   ```powershell
   # Config import check
   python -c "from scout.config import *; print(EXTRACTION_MODEL, BRIEF_MODEL)"

   # Offline LangGraph interrupt / Command(resume=...) / MemorySaver check
   python scripts/toy_interrupt.py

   # Live LLM + Adzuna API smoke check (requires .env keys)
   python scripts/smoke_check.py
   ```
