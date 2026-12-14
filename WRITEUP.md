# Talent Market Scout Agent — Engineering Write-Up

## Architecture

Talent Market Scout Agent is built as a stateful **LangGraph** (`StateGraph` + `MemorySaver`) workflow that separates **deterministic computation** from **LLM reasoning** across 14 nodes:

1. **Structured Intake & Clarification (`intake` -> `assess_clarity` -> `clarify`)**: Converts free-text requests into a typed `HiringRequest` and evaluates 5 mandatory search slots (`role`, `location`, `seniority`, `remote`, `currency`) plus 2 optional personalization slots (`budget`, `company_context`). If all mandatory slots are clear, clarification is skipped cleanly (`0` questions).
2. **Search Planning & Tool Loop (`plan_search` -> `approve_plan` -> `fetch_agent` <-> `tools` -> `collect` -> `broaden_search`)**: Translates clarified slots into a `SearchPlan` and invokes a single LangChain `@tool` (`search_jobs`) backed by an `httpx` + `tenacity` Adzuna client that fetches pages concurrently (`ADZUNA_RESULTS_PER_PAGE = 50`). When relevant postings fall below `MIN_POSTINGS = 100`, `broaden_search` runs up to `MAX_BROADEN_RETRIES = 2` expansion steps (widening `max_days_old` along `(30, 60, 90)`, dropping city-level specificity when needed, or adding title synonyms).
3. **Parallel Batch Extraction (`dispatch_batches` -> `analyse_batch` × N -> `merge_analysis`)**: Fans out batches of 50 postings (`BATCH_SIZE = 50`) using LangGraph `Send` workers, truncating descriptions to `SNIPPET_MAX_CHARS = 450` and extracting normalized skills, seniority signals, work-mode hints, and employer names with structured Pydantic output (`EXTRACTION_MODEL = google_genai:gemini-3.1-flash-lite`).
4. **Deterministic Math & Grounded Synthesis (`write_brief` -> `finalize`)**: All market metrics — salary annualization (`2080` hours / `12` months / `52` weeks / `260` days), static FX conversion (`FX_RATES_TO_USD`), 1%–99% quantile outlier trimming (`OUTLIER_TRIM_MIN_SAMPLES = 20`), P25/median/P75 percentiles (`MIN_DISCLOSED_SALARIES = 5`), confidence tiers, and demand-proxy **Hiring outlook** — are computed in Python (`scout.stats`) before `BRIEF_MODEL` writes the narrative. Every `MarketBrief` draft is validated (`validate_brief_draft`) against `MarketStats` and valid posting IDs (`LLM_MAX_VALIDATION_RETRIES = 2`) before rendering `brief.json` and `brief.md`.

## Human-in-the-Loop

Human-in-the-loop (HITL) uses LangGraph's native `interrupt(...)` + `Command(resume=...)` backed by a `MemorySaver` checkpointer:
- **Zero-friction clear path**: Requests like `"Mid-level Data Analyst in Bangalore, hybrid, INR"` bypass `clarify` entirely (`questions.json = []`).
- **Umbrella-role & missing-slot refinement**: Ambiguous inputs like `"Engineer, Texas"` trigger a deterministic umbrella-role check (`Engineer`, `Analyst`, `Developer`, `Manager`, `PM`, `Designer`, `Consultant`, `Architect`, `Scientist`) alongside missing mandatory slots (`seniority`, `remote`, `currency`), pausing with 1–3 closed-choice questions per round (`MAX_QUESTIONS_PER_ROUND = 3`). Optional `budget` and `company_context` prompts piggyback only when spare slots remain in the round and never block search.
- **Bounded termination**: Each blocking slot is re-asked at most `MAX_ASKS_PER_SLOT = 3` times before applying a sensible default (and logging an explicit assumption), capped globally at `SAFETY_MAX_ROUNDS = 10`.
- **Optional plan gate**: `approve_plan` (enabled via `--approve-plan` or UI toggle) lets recruiters inspect or override `title_variants` and `where` before live API calls run.

## Failure Modes & Guardrails

- **Generic umbrella queries & noisy results**: Deterministic umbrella detection prevents searching bare `"Engineer"` or `"Analyst"` without a subrole focus; relevance filtering in `collect` further strips mismatched titles/work modes before stats are computed.
- **Predicted or malformed Adzuna salaries**: `salary_is_predicted` flags are stripped from compensation math (e.g., 68 predicted salaries excluded in the Texas Software Engineer sample), non-annual periods are normalized or dropped with warnings, and implausible outliers outside `[1500, 2_000_000]` USD/year or 1%–99% tails are trimmed. If `< 5` disclosed salaries remain (as in Bangalore Data Analyst with `n = 3`), percentiles are omitted rather than guessed.
- **Thin or unsupported markets**: Sub-100 relevant samples trigger `broaden_search` (up to 2 retries); unsupported Adzuna countries or zero-posting outcomes terminate gracefully via `finalize` with explicit run notes and zero fabricated statistics.
- **LLM hallucinations & transient API drops**: Strict Pydantic structured output, evidence-ID verification (`validate_brief_draft`), deterministic stat-locking fallback on validation exhaustion, and `tenacity` retries + model cross-fallback (`google_genai:gemini-3.5-flash-lite` <-> `google_genai:gemini-3.1-flash-lite`) keep outputs reproducible and crash-resilient.

## What's Next

1. **Persistent checkpointer**: Swap `MemorySaver` for `SqliteSaver` or `PostgresSaver` so paused HITL threads survive Streamlit/server restarts and enable multi-user sharing.
2. **Full JD enrichment & supply-side signals**: Fetch full job pages where permitted or pair Adzuna demand data with applicant/supply metrics so `Hiring outlook` reflects true supply-demand tightness rather than a demand-only proxy.
3. **Live FX & expanded job boards**: Replace static `FX_RATES_TO_USD` (`FX_RATES_AS_OF = "2026-12-01"`) with cached daily FX rates and add secondary job-board connectors (e.g., Greenhouse/Lever/SerpAPI) for countries outside Adzuna's 19-country coverage.
