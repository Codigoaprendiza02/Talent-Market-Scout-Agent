# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that converts ambiguous or detailed hiring requests into evidence-backed **Talent Market Briefs** (`brief.json` and `brief.md`) powered by live **Adzuna Jobs API** market data and **Google Gemini** (`langchain-google-genai`).

## What It Does

1. **Natural-language intake & slot extraction (`intake`, `assess_clarity`)**
   - Accepts free-text prompts (e.g., `"Mid-level Data Analyst in Bangalore, hybrid, INR"` or `"Engineer, Texas"`) or structured inputs.
   - Extracts five **mandatory** search slots (`role`, `location`, `seniority`, `remote`, `currency`) and two **optional** personalization slots (`budget`, `company_context`).
   - Enforces an umbrella-role guard (`Engineer`, `Analyst`, `Developer`, `Manager`, `PM`, `Designer`, `Consultant`, `Architect`, `Scientist`) so generic titles trigger specific subrole clarification instead of noisy searches.
2. **Bounded Human-in-the-Loop clarification (`clarify`)**
   - Skips clarification completely (0 questions) when all 5 mandatory slots are clear.
   - Pauses via LangGraph `interrupt(...)` when mandatory slots are missing, asking 1–3 closed-choice questions per round (plus optional `budget` / `company_context` when spare slots exist) until mandatory details are resolved (with bounded re-asks via `MAX_ASKS_PER_SLOT = 3` and `SAFETY_MAX_ROUNDS = 10`).
3. **Structured search planning & Adzuna tool execution (`plan_search`, `fetch_agent`, `tools`, `collect`, `broaden_search`)**
   - Translates the clarified request into a `SearchPlan` (title variants, Adzuna country code, `where` location, `max_days_old`, `target_n`).
   - Fetches pages concurrently via `search_jobs` (`httpx` + `tenacity` retries), deduplicates postings, strips predicted salaries (`salary_is_predicted`), and logs explicit warnings.
   - Automatically triggers up to `MAX_BROADEN_RETRIES = 2` broadening steps (expanding `max_days_old` along `(30, 60, 90)`, widening location scope, or adding title synonyms) whenever relevant postings fall below `MIN_POSTINGS = 100`.
4. **Parallel batch skill/seniority/remote extraction (`dispatch_batches`, `analyse_batch`, `merge_analysis`)**
   - Uses LangGraph `Send` fan-out across 50-posting batches (`BATCH_SIZE = 50`) in parallel to extract normalized skills, seniority signals, work-mode hints, and employer mentions without blowing context limits.
5. **Deterministic market math & grounded brief synthesis (`write_brief`, `finalize`)**
   - Computes salary statistics deterministically in `scout.stats` (period annualization, static FX conversion, outlier trimming, P25 / median / P75 percentiles when at least `MIN_DISCLOSED_SALARIES = 5` disclosed salaries exist), confidence tiers, and demand-proxy **Hiring outlook** (`Favourable`, `Competitive`, `Hard to fill`, `Unknown`).
   - Synthesizes a 5-section brief (`Summary`, `Insights`, `Recommendations`, `Hiring outlook`, `Run notes`) including a draft job description (`suggested_job_description`) and listing-grounded competitor/budget notes when personalization inputs were provided.
   - Validates every cited evidence posting ID and numeric stat against `MarketStats` and re-runs up to `LLM_MAX_VALIDATION_RETRIES = 2` if validation fails.

---

## Design Flow & Architecture

### End-to-End Design Flow

```mermaid
flowchart TD
    U(["User Request: CLI or Streamlit Text Input"]) --> IN["intake: Extract 5 mandatory slots + 2 optional personalization slots"]
    IN --> AC["assess_clarity: Check slot coverage & umbrella-role guard"]

    AC -->|"Missing mandatory slots or umbrella role"| CL["clarify: HITL interrupt() — 1 to 3 closed-choice questions"]
    CL -->|"Command(resume=answers)"| AC
    AC -->|"Empty / garbage after safety backstop"| FIN

    AC -->|"All 5 mandatory slots resolved"| PS["plan_search: Build SearchPlan (title variants, country, where, days, target_n)"]
    PS --> AP{"approve_plan (optional HITL gate)"}
    AP --> FA["fetch_agent ↔ tools (search_jobs via Adzuna API)"]
    FA --> COL["collect: Deduplicate, normalize salaries, filter relevance"]

    COL -->|"< 100 relevant postings & retries < 2"| BR["broaden_search: Add synonyms / widen location / expand days (30 → 60 → 90)"]
    BR --> FA

    COL -->|"0 postings or API failure"| FIN
    COL -->|"Enough postings (>= 100) or retries == 2"| DB["dispatch_batches: Fan out 50-posting chunks via Send"]

    DB -->|"Parallel worker 1..N"| AB["analyse_batch: Extract skills, seniority, work mode, employers"]
    AB --> MA["merge_analysis: Deterministic scout.stats math (median, P25/P75, outlook, confidence)"]

    MA --> WB["write_brief: LLM narrative + draft JD + competitor notes + MarketStats validation"]
    WB --> FIN["finalize: Render brief.json, brief.md, and questions.json"]
    FIN --> OUT(["Talent Market Brief Output"])
```

### Compiled LangGraph Topology

Generated directly from `build_graph().get_graph().draw_mermaid()`:

<details>
<summary>Show raw LangGraph state-machine edges</summary>

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_clarity(assess_clarity)
	clarify(clarify)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_agent(fetch_agent)
	tools(tools<hr/><small><em>__tools = search_jobs</em></small>)
	collect(collect)
	broaden_search(broaden_search)
	dispatch_batches(dispatch_batches)
	analyse_batch(analyse_batch)
	merge_analysis(merge_analysis)
	write_brief(write_brief)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge_analysis;
	approve_plan --> fetch_agent;
	assess_clarity -.-> clarify;
	assess_clarity -.-> finalize;
	assess_clarity -.-> plan_search;
	broaden_search --> fetch_agent;
	clarify --> assess_clarity;
	collect -.-> broaden_search;
	collect -.-> dispatch_batches;
	collect -.-> finalize;
	dispatch_batches -.-> analyse_batch;
	dispatch_batches -.-> merge_analysis;
	fetch_agent -.-> collect;
	fetch_agent -.-> tools;
	intake --> assess_clarity;
	merge_analysis --> write_brief;
	plan_search --> approve_plan;
	tools --> fetch_agent;
	write_brief --> finalize;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

</details>

---

## Setup

### 1. Create and activate a Python 3.11+ virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure API keys

Copy `.env.example` to `.env` and fill in your credentials:

```env
GOOGLE_API_KEY=...
ADZUNA_APP_ID=...
ADZUNA_APP_KEY=...
```

Optional overrides (in `.env` or environment):
- `SCOUT_EXTRACTION_MODEL` (default `google_genai:gemini-3.1-flash-lite`)
- `SCOUT_BRIEF_MODEL` (default `google_genai:gemini-3.5-flash-lite`)
- `SCOUT_FALLBACK_MODEL` (default `google_genai:gemini-3.5-flash-lite`)
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`

---

## Running the Agent

### CLI (`python -m scout.cli`)

Free-text clear request (runs straight through with 0 questions):

```powershell
.\.venv\Scripts\python.exe -m scout.cli "Mid-level Data Analyst in Bangalore, hybrid, INR" --verbose
```

Ambiguous request (pauses with interactive numbered clarification options):

```powershell
.\.venv\Scripts\python.exe -m scout.cli "Engineer, Texas" --verbose
```

With optional personalization flags and custom output folder (exports `brief.json`, `brief.md`, and `questions.json`):

```powershell
.\.venv\Scripts\python.exe -m scout.cli "Senior Backend Engineer, San Francisco, remote, USD" --budget "180k-210k USD" --company "Series B fintech building real-time payments" --out-dir outputs\my_run --verbose
```

Optional `--approve-plan` pauses after `plan_search` so you can inspect or override `title_variants` / `where` before fetching.

### Streamlit Web App (`app.py`)

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The Streamlit UI provides:
- Single text-area hiring request intake (plus quick example buttons)
- Live clarification Q&A cards wired to LangGraph `Command(resume=...)` across reruns via cached `MemorySaver`
- Tabbed `Brief (Markdown)` and `Structured JSON` views, download buttons for `brief.md` and `brief.json`, and an inspection sidebar for `questions.json` and `SearchPlan`

### Sample Runs

Pre-generated live sample runs live in `samples/`:
- `samples/clear_data_analyst_bangalore/` (`brief.json`, `brief.md`, `questions.json` = `[]`)
- `samples/ambiguous_engineer_texas/` (`brief.json`, `brief.md`, `questions.json` with 2-round Q&A transcript)

---

## Tests & Smoke Checks

Run the full offline unit & contract test suite (no external network or API keys required):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Optional live verification scripts in `scripts/` (require valid `.env` keys and network access):
- `scripts/smoke_check.py`: validates Adzuna + Gemini + toy LangGraph interrupt/resume connectivity
- `scripts/check_adzuna_live.py`: tests live Adzuna pagination/normalization
- `scripts/check_phase3_live.py` through `scripts/check_phase7_live.py`: incremental live integration checks

---

## Configuration Knobs (`src/scout/config.py`)

| Constant | Default | Purpose |
|---|---|---|
| `EXTRACTION_MODEL` | `google_genai:gemini-3.1-flash-lite` | Fast structured extraction (`intake`, `clarify`, `plan_search`, `analyse_batch`) |
| `BRIEF_MODEL` | `google_genai:gemini-3.5-flash-lite` | Brief synthesis (`write_brief`) and `fetch_agent` orchestration |
| `FALLBACK_MODEL` | `google_genai:gemini-3.5-flash-lite` | Cross-model retry target on transient errors or validation exhaustion |
| `MAX_QUESTIONS_PER_ROUND` | `3` | Maximum clarifying questions shown per HITL pause |
| `MAX_ASKS_PER_SLOT` | `3` | Cap on re-asking the same blocking slot before applying a default |
| `SAFETY_MAX_ROUNDS` | `10` | Hard backstop on clarification loops |
| `ENABLE_PLAN_APPROVAL` | `False` | Gate for pausing at `approve_plan` before Adzuna search |
| `MIN_POSTINGS` | `100` | Minimum relevant postings before stopping search without broadening |
| `MAX_BROADEN_RETRIES` | `2` | Maximum broaden cycles triggered when relevant count `< MIN_POSTINGS` |
| `TARGET_N` / `MAX_N` | `150` / `400` | Target postings per run / hard API cap per search |
| `MAX_DAYS_OLD_LADDER` | `(30, 60, 90)` | Recency window progression during broadening |
| `BATCH_SIZE` | `50` | Postings per parallel `analyse_batch` worker |
| `MIN_DISCLOSED_SALARIES` | `5` | Minimum non-predicted salaries required to report P25 / median / P75 |
| `FX_RATES_AS_OF` | `"2026-12-01"` | Reference date of static FX table (`FX_RATES_TO_USD`) |

---

## Known Limitations

- **Snippet-only Adzuna descriptions**: Adzuna search responses return truncated descriptions (`SNIPPET_MAX_CHARS = 450` sent to batch extractors), so full job descriptions or unlisted benefits/requirements may be incomplete. Every brief explicitly logs `"descriptions are Adzuna snippets (not full job descriptions)"`.
- **Demand-only Hiring Outlook proxy**: Adzuna exposes employer demand (active volume, 14-day freshness, top-5 employer share, salary dispersion, skill count) rather than applicant supply, so the outlook rating (`Favourable`, `Competitive`, `Hard to fill`, `Unknown`) is strictly a demand-side proxy.
- **In-memory checkpointer**: `build_graph()` uses LangGraph `MemorySaver` by default. Clarification interrupts survive across turns within the same process (CLI run or cached Streamlit session), not across server restarts unless swapped for a persistent checkpointer (e.g., SQLite/Postgres).
- **Adzuna country coverage**: Search is limited to Adzuna-supported countries listed in `COUNTRY_CURRENCIES` (`in`, `us`, `gb`, `au`, `ca`, `de`, `fr`, `nl`, `sg`, `nz`, `za`, `br`, `pl`, `at`, `be`, `ch`, `es`, `it`, `mx`). Requests outside those countries surface a clear unsupported-country run note instead of fabricating data.
- **Static FX rates**: Cross-currency reporting uses the static `FX_RATES_TO_USD` lookup table stamped with `FX_RATES_AS_OF = "2026-12-01"`, rather than live FX quotes.
