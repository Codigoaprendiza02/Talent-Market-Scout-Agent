# PRD — Talent Market Scout Agent

**Project:** Joveo AI Enablement Intern technical assessment
**Owner:** Riyanshi Verma · **Mode:** Individual · **Time box:** 3 days
**Stack:** Python 3.11 · LangGraph · LangChain · Pydantic v2 · Adzuna API · Streamlit (minimal UI)

> Rule from the assessment: do **not** commit the assessment PDF to the repo. Keep API keys in `.env` only.

---

## 1. Product summary

A human-in-the-loop agent, built as an explicit LangGraph `StateGraph`, that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed **market brief**: how many jobs are open, what they pay, which skills employers want, and how hard the role is to fill. If the request is ambiguous, the graph **pauses**, asks 1–3 questions, and **resumes** from the same point with the answers.

### 1.1 Goals (map directly to the scoring rubric)

| Rubric area | Weight | How this PRD addresses it |
|---|---|---|
| Graph architecture & state | 25% | Typed state, small single-purpose nodes, both routing decisions as conditional edges |
| HITL & robustness | 20% | `interrupt()` + `Command(resume=...)` + checkpointer; every edge case has a defined behaviour and a test |
| Output quality | 20% | **Code computes every number; the LLM only writes prose.** Each insight carries posting IDs as evidence |
| Prompting & structured output | 15% | Pydantic schemas on every LLM call, validation, retry, fallback model |
| Code quality & README | 10% | Small modules, fixtures, tests, `.env.example`, clear README |
| Good-to-have / stretch | 5% | Plan-approval pause, `Send` parallel batches, Streamlit UI, deploy, Store memory |
| Write-up | 5% | Honest failure-modes section prepared as we build (Section 12) |

### 1.2 Non-goals

- No scraping, no off-the-shelf salary/labour-market product as the core.
- No chat-style UI, auth, database, or multi-user scaling.
- No claims about talent *supply* (Adzuna has demand-side data only; see the outlook limits in Phase 6).

### 1.3 Scope tiers (cut from the bottom if time runs short)

1. **MUST** — StateGraph + typed state · `interrupt`/`Command(resume)` · `MemorySaver` · two conditional edges · `@tool` jobs API bound to the model · Pydantic structured brief · edge-case handling · README, 2 samples, write-up, demo.
2. **SHOULD** — Minimal Streamlit UI · plan-approval second pause · `Send` parallel batches · malformed-output retry + fallback model.
3. **BONUS** — Deployed link · LangGraph `Store` for remembered preferences (currency, country).

---

## 2. Architecture

### 2.1 Graph

```
START → intake → assess_clarity ──(unclear)──→ clarify [interrupt] ──→ assess_clarity
                       │
                    (clear)
                       ↓
                  plan_search → approve_plan [interrupt, optional] → fetch_agent ⇄ tools → collect
                                                                          ↑                   │
                                                                          │            (enough OR retries == 2)──→ dispatch_batches
                                                                     broaden_search ←─(too few)                        │ Send × N
                                                                                                                       ↓
                                                                                                                 analyse_batch (parallel)
                                                                                                                       ↓
                                                                                                                  merge_analysis
                                                                                                                       ↓
                                                                                                                  write_brief → finalize → END
```

**Two required routing decisions (conditional edges):**

| Decision | Router function | Routes to |
|---|---|---|
| Request clear? | `route_after_clarity(state)` | `plan_search` when every *blocking* slot (role, location) is resolved, or defaulted by the stop rules in Phase 3; else `clarify`. No fixed round limit — it asks until clear, in the fewest questions possible |
| Enough postings? | `route_after_collect(state)` | `dispatch_batches` if `len(postings) >= min_postings` or `retries >= 2`; else `broaden_search` |

Extra safe exit: if the API is fully down or 0 postings after retries → `finalize` with a "could not produce brief" result (never a fabricated brief).

### 2.2 State schema (typed; explain field by field in the interview)

```python
class ScoutState(TypedDict, total=False):
    # Input
    request: HiringRequest                         # role, location, seniority?, remote?, currency?, raw_text
    # Clarification (HITL #1)
    slots: dict[str, SlotState]                    # role, location (blocking) + seniority, remote, currency (non-blocking): value, status, candidates
    clarity: ClarityAssessment                     # is_clear, plus this round's questions[1..3] (built from unresolved blocking slots)
    qa_log: Annotated[list[QA], operator.add]      # every question (tagged with its slot) + answer, appended across rounds
    clarify_rounds: int                            # rounds so far (progress tracking + safety backstop, not a cap on clarity)
    # Planning (HITL #2, optional)
    plan: SearchPlan                               # title_variants, country, where, max_days_old, target_n, exclude_terms
    plan_approved: bool
    # Fetching
    messages: Annotated[list[AnyMessage], add_messages]  # tool-calling scratchpad ONLY (no postings in here)
    postings: list[Posting]                        # deduped + relevance-gated; the single source of truth
    api_total_count: int                           # "count" reported by the API for the final query
    retries: int                                   # broaden loop guard (max 2)
    fetch_errors: Annotated[list[str], operator.add]
    # Analysis
    batch_results: Annotated[list[BatchResult], operator.add]  # reducer lets parallel Send branches write safely
    stats: MarketStats                             # deterministic numbers (demand, pay, skills)
    # Output
    brief: MarketBrief
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]  # assumptions, warnings, degradations
```

**Why this shape:** one typed object per concern; reducers (`operator.add`, `add_messages`) only where parallel or repeated writes happen; postings stay *out* of `messages` so the LLM context never balloons.

### 2.3 Design principles (these are your interview answers)

1. **Code owns numbers, the LLM owns language.** Counts, medians, percentiles, shares, top employers and recency are computed in Python from normalised postings. The LLM extracts skills from text and writes the narrative. This is what makes "every number traces back to real postings" true.
2. **Structured output everywhere.** Each LLM call returns a Pydantic model via `with_structured_output`. Nothing is regex-parsed from free text.
3. **Fail soft, say so.** Every degradation (rate limit, broadened search, thin data, vague answer) appends to `run_notes` and surfaces in the brief.
4. **Idempotent nodes.** On resume, LangGraph re-runs the interrupted node from its start; side effects must sit *after* `interrupt()`.
5. **Config over constants.** Thresholds (min postings, confidence levels, batch size, retry limits) live in one `config.py` so they can be explained and tuned.
6. **Ask the minimum, then stop.** Clarification is slot-based: only unresolved *blocking* slots are asked, all in one pause, never repeated, with closed options to keep answers parseable. The loop runs as many rounds as real ambiguity requires and ends the moment the blocking slots are resolved.

---

## 3. Data contracts (Pydantic models — build first, see Phase 1)

| Model | Key fields |
|---|---|
| `HiringRequest` | `role`, `location`, `seniority?`, `remote?: Literal["remote","onsite","hybrid"]`, `currency?`, `raw_text` |
| `SlotState` | `name: Literal["role","location","seniority","remote","currency"]`, `value?`, `status: Literal["resolved","ambiguous","missing","no_preference","defaulted"]`, `candidates: list[str]`, `blocking: bool` |
| `ClarityQuestion` | `slot`, `text`, `options: list[str]` (closed choices; UI always adds "Other" and "No preference") |
| `ClarityAssessment` | `is_clear: bool`, `questions: list[ClarityQuestion]` (len 1–3 when unclear), `ambiguity_reasons: list[str]` |
| `QA` | `slot`, `question`, `answer`, `round` |
| `SearchPlan` | `title_variants: list[str]`, `country_code`, `where`, `max_days_old`, `target_n`, `exclude_terms` |
| `Posting` | `id`, `title`, `company`, `location`, `created: datetime`, `description` (snippet), `salary_min?`, `salary_max?`, `salary_period`, `salary_is_predicted: bool`, `currency`, `url` |
| `BatchResult` | `items: list[{posting_id, skills: list[str]}]` |
| `MarketStats` | `demand{n_relevant, api_total, pct_last_14d, top_employers[(name,count)]}` · `comp{currency, period, n_disclosed, disclosure_rate, median, p25, p75, n_predicted_excluded}` · `skills[{name, count, share}]` · `quality_flags[]` · `outlook_signals{}` |
| `Insight` | `statement`, `dimension: Literal["demand","compensation","skills"]`, `confidence: Literal["High","Medium","Low"]`, `n_postings`, `evidence_ids: list[str]` |
| `MarketBrief` | `summary`, `insights[]`, `recommendations{job_title, salary_band{min,max,currency,period,basis}, top_skills[]}`, `outlook{rating: Literal["Favourable","Competitive","Hard to fill"], reason}`, `run_notes{questions_asked, answers, postings_analysed, retries_used, assumptions[], warnings[]}` |

---

## 4. Phased plan

**Day map:** Day 1 → Phases 0–3 · Day 2 → Phases 4–6 · Day 3 → Phases 7–9.
Every phase follows the same template: **Goal → Build → Design notes → Internal-flow checks → Output checks (exit criteria).** Do not start a phase until the previous exit criteria pass.

---

### Phase 0 — Project setup & foundations *(Day 1, ~1 h)*

**Goal:** A clean repo where the LLM and the jobs API both answer one trivial call.

**Build**
- Repo layout:
  ```
  talent-scout/
  ├─ src/scout/
  │  ├─ config.py        # thresholds, model names, limits
  │  ├─ schemas.py       # all Pydantic models + ScoutState
  │  ├─ llm.py           # model factory, structured-call helper (retry + fallback)
  │  ├─ tools/adzuna.py  # client + @tool
  │  ├─ nodes/           # intake.py clarify.py plan.py fetch.py analyse.py brief.py
  │  ├─ stats.py         # pure functions: salary normalise, percentiles, skill merge
  │  ├─ render.py        # MarketBrief → Markdown
  │  ├─ graph.py         # build_graph(checkpointer, store=None)
  │  └─ cli.py
  ├─ app.py              # Streamlit UI
  ├─ tests/ + tests/fixtures/
  ├─ samples/
  ├─ .env.example  .gitignore  README.md  pyproject.toml
  ```
- `.gitignore` includes `.env`, `__pycache__`, and the assessment PDF filename.
- `.env.example`: `ANTHROPIC_API_KEY=` (or chosen provider), `ADZUNA_APP_ID=`, `ADZUNA_APP_KEY=`, optional `LANGSMITH_*`.
- Dependencies: `langgraph`, `langchain`, `langchain-anthropic` (or provider package), `pydantic`, `httpx`, `tenacity`, `python-dotenv`, `streamlit`, `pytest`.

**Design notes**
- Use `langchain.chat_models.init_chat_model` so the provider is a config switch and a fallback model is trivial.
- Pin versions in `pyproject.toml`; LangGraph APIs (`interrupt`, `Command`, `Send`) have shifted between releases, so verify signatures against the installed version.

**Human actions (cannot be delegated to a coding agent)**

These need your accounts, keys, or decisions. Everything else in Phase 0 (folder layout, `config.py`, `.gitignore`, smoke scripts) can be generated.

1. **Get the API keys**
   - [ ] **Adzuna:** register at developer.adzuna.com and copy `app_id` and `app_key`. Check the free-tier rate limits on your dashboard; they cap how many test runs you can do per day.
   - [ ] **LLM provider:** create a key (Claude, OpenAI or Gemini) and set a spending cap or alert. All API costs are yours.
   - [ ] *Optional:* a LangSmith key for tracing.
2. **Make three decisions**
   - [ ] **Models:** one cheaper model for skill extraction, one stronger model for the brief, and a different model as the fallback.
   - [ ] **Countries:** confirm your Adzuna key returns results for both `in` (India) and `us` (Texas); the two sample runs need both.
   - [ ] **UI framework:** Streamlit (default in this PRD) or FastAPI.
3. **Create the environment**
   - [ ] Install Python 3.11+ and create a virtual environment.
   - [ ] Create a **public** GitHub repo, clone it, and add `.gitignore` before the first commit.
   - [ ] Keep the assessment PDF outside the repo folder, or ignore its filename.
4. **Secrets**
   - [ ] Copy `.env.example` to `.env` and fill in the keys.
   - [ ] Run `git status` and confirm `.env` is not tracked. If a key is ever committed, rotate it; deleting the file is not enough.
5. **Toolchain check**
   - [ ] Install dependencies and record the exact LangGraph and LangChain versions in `pyproject.toml`.
   - [ ] Run a 20-line toy graph using `interrupt()`, `Command(resume=...)` and `MemorySaver`, to confirm the API matches the installed version before Day 2.
   - [ ] Open the Adzuna docs and confirm the endpoint and parameter names used in Phase 2.
6. **Sanity checks**
   - [ ] Your network or VPN does not block `api.adzuna.com` or your LLM provider.
   - [ ] Both smoke tests pass from a fresh terminal, so keys come from `.env` and not from shell history.

**Internal-flow checks**
- `python -c "from scout.config import *"` imports cleanly.
- Smoke script prints one LLM reply and one Adzuna JSON response (status 200).

**Output checks (exit criteria)**
- [ ] `git status` shows no `.env` and no PDF tracked.
- [ ] LLM smoke call and Adzuna smoke call both succeed from a fresh shell.
- [ ] All "Human actions" items above are ticked, including the toy `interrupt`/`Command` graph.

---

### Phase 1 — Contracts: schemas, state, config *(Day 1, ~1.5 h)*

**Goal:** Every data shape and every threshold exists before any logic does.

**Build**
- All models in Section 3 plus `ScoutState` with reducers (Section 2.2).
- `config.py`:

  | Setting | Default | Reason |
  |---|---|---|
  | `MIN_POSTINGS` | 30 | Below this, percentiles and skill shares are unstable |
  | `MAX_BROADEN_RETRIES` | 2 | Spec |
  | `MAX_QUESTIONS_PER_ROUND` | 3 | Spec: 1–3 questions per pause |
  | `MAX_ASKS_PER_SLOT` | 3 | A slot may be re-asked (each time narrower) up to this many times, then it is defaulted and logged. Raise it if you want more persistence |
  | `SAFETY_MAX_ROUNDS` | 8 | Backstop against bugs or adversarial input only; never reached in normal use |
  | `TARGET_N` / `MAX_N` | 100 / 400 | Cost and latency cap |
  | `BATCH_SIZE` | 50 | Reliable extraction per LLM call; >200 postings → ≥5 batches |
  | `MAX_DAYS_OLD` ladder | 30 → 60 → 90 | Broadening step |
  | Confidence thresholds | see Phase 6 | Set and justified in one place |

**Design notes**
- Add `Field` constraints that encode rules: `questions: list[str] = Field(min_length=0, max_length=3)`, `n_postings: int = Field(ge=0)`, `Literal` for outlook and confidence. Invalid output then fails loudly at parse time.

**Internal-flow checks**
- Unit tests: models reject 4 questions, an unknown outlook value, a negative `n_postings`.
- `ScoutState` imports with no circular dependencies.

**Output checks**
- [ ] `pytest tests/test_schemas.py` green.
- [ ] You can explain each state field and its reducer (or lack of one) in one sentence.

---

### Phase 2 — Jobs tool: Adzuna client + `@tool` *(Day 1, ~2 h)*

**Goal:** One reliable, testable tool the model can call; messy API data becomes clean `Posting` objects.

**Build**
- `adzuna.py` with two layers:
  1. **Client** (`httpx`): `GET /v1/api/jobs/{country}/search/{page}` with `app_id`, `app_key`, `what`, `where`, `results_per_page=50`, `max_days_old`, `sort_by=date`, plus `what_or` / `title_only` where useful. Paginate to the requested `target_n`.
  2. **Tool**: `@tool(response_format="content_and_artifact") def search_jobs(title, where, country_code, max_days_old, max_results) -> (summary_str, list[Posting dicts])`.
- The **content** returned to the model is a short summary (count, error status, example titles). The **artifact** carries the full postings, which are collected in code and never enter the LLM context.
- Normalise: parse `created`, map `salary_is_predicted` to a bool, tag the currency from the country, carry `count` (API total) through.
- Dedupe: by `id`, then by a fingerprint of `(normalised title, company, location)` to catch reposts.
- Resilience: `tenacity` exponential backoff with jitter on 429, 5xx, timeouts (max 3 attempts, 10 s timeout). On final failure the tool **returns an error summary** (status `error`) rather than raising, so the graph decides what to do.

**Design notes**
- Adzuna's `description` is a truncated snippet. Skill counts therefore reflect snippets, not full job descriptions. Record this in the README limitations and in `run_notes`.
- Salary rules (all in `stats.py`, pure functions, fully unit-tested): exclude predicted salaries from "disclosed pay"; annualise (hourly × 2080, monthly × 12 etc.); use the midpoint of min/max; drop implausible outliers (e.g. outside p1–p99 or below a sanity floor).
- Verify the exact endpoint, params and country codes in the Adzuna docs before coding.

**Internal-flow checks**
- Run the tool standalone for 3 queries: normal ("data analyst", "Bangalore", `in`), niche ("quantum firmware engineer", small town), junk ("zzzxxqq").
- Record one real response as a fixture: `tests/fixtures/adzuna_data_analyst_bangalore.json`.
- Simulate a 429 and a timeout with a mock; confirm retries happen and a structured error comes back.

**Output checks**
- [ ] Normal query → ≥ 50 `Posting` objects, no duplicate IDs, every `created` parsed.
- [ ] Junk query → empty list plus a clean summary, no exception.
- [ ] 429 mock → 3 attempts, then error summary (not a crash).
- [ ] `pytest tests/test_adzuna.py tests/test_stats.py` green.

---

### Phase 3 — Graph skeleton, intake, and the adaptive clarifying loop *(Day 1, ~3.5 h)*

**Goal:** An end-to-end skeleton: intake → clarity decision → pause/resume loop → stub for the rest. The loop may ask as many rounds of questions as real ambiguity requires, but it must reach full clarity with the **fewest questions possible** and **stop the moment clarity is reached**.

**Clarity model (slot-based)**

| Slot | Blocking? | Resolved when | If the user says "any / no preference" |
|---|---|---|---|
| `role` | **Yes** | Exactly one profession / title family ("Data Analyst", "Software Engineer") | Use the broadest reading the user gave ("Engineer" → generic engineer titles); log assumption |
| `location` | **Yes** | One place the API can search (city, state/region, or country) and a country code | Search the whole country; log assumption |
| `seniority`, `remote`, `currency` | No | Provided, or silently defaulted (any / any / the country's currency) | n/a — **never asked**; defaults go to `run_notes` |

- A slot is *ambiguous* only if two or more plausible readings would produce **different searches**. Ambiguity that wouldn't change the search is not worth a question.
- Region-level locations ("Texas", "Karnataka") count as resolved at region scope, with an assumption logged ("Texas read as the whole state"). Place names that match several places ("Springfield", "Georgia") are ambiguous. Config flag `ASK_REGION_SCOPE` (default off) switches to asking about city vs. state if you prefer to mirror the assessment's wording.
- Contradictory inputs ("senior intern") make the affected slot ambiguous.

**Build**
- `build_graph(checkpointer)` compiles the `StateGraph` with `MemorySaver`.
- Nodes:
  - `intake`: parse free text and/or form fields into `HiringRequest` (structured output); trim and normalise.
  - `assess_clarity` (the single place that interprets input): one structured LLM call that receives the original request **plus the full `qa_log`** and returns a `SlotState` for every slot. Because it re-derives slots from the whole history each round, an answer that volunteers extra information ("software, and I want remote") fills those slots too, and nothing already resolved is ever re-asked. Then **code** (not the LLM) does the rest:
    1. Collect blocking slots that are `ambiguous` or `missing`.
    2. Apply the stop rules (below) to default any slot that has exhausted its asks.
    3. If none remain → `is_clear = True`, write the resolved values into `request`.
    4. Otherwise build up to `MAX_QUESTIONS_PER_ROUND` questions — **one per unresolved blocking slot, all in the same pause**, ordered by impact on the search.
  - `clarify`:
    ```python
    answers = interrupt({"round": n, "questions": [q.model_dump() for q in clarity.questions]})  # pauses here
    # code after this line runs only on resume
    return {"qa_log": [QA(slot=q.slot, question=q.text, answer=a, round=n) ...],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}
    ```
    Edge back to `assess_clarity` (no separate interpretation node).
  - `route_after_clarity`: pure function on `clarity.is_clear`; clear → `plan_search`, else → `clarify`.
- Stub `plan_search` that just ends, until Phase 4.

**Rules that keep the question count minimal**
1. **Batch, don't drip.** Every outstanding blocking question goes into one pause; two unclear slots never cost two rounds.
2. **Closed options first.** Each question offers 3–5 concrete options derived from `candidates`, plus *Other* and *No preference*. Closed answers parse reliably, which avoids follow-up rounds.
3. **Never repeat.** A resolved slot is never asked again; a re-asked slot gets a *narrower* question that builds on the partial answer (for example "tech stuff" → "Software, or hardware/electrical?"), never the same text.
4. **One answer can resolve several slots.** Free-text replies are interpreted against all slots.
5. **Non-blocking details are never asked.**
6. **Stop immediately.** The moment both blocking slots are resolved, the loop ends; unknown optional slots do not keep it alive.

**Stop rules (how the loop is guaranteed to end)**
- "No preference / any / doesn't matter" is a **valid resolution**, not a failure: the slot becomes `no_preference` with its default, logged as an assumption. This lets the user end the loop at any point.
- An answer that is off-topic or unparseable leaves the slot unresolved. Each slot may be asked at most `MAX_ASKS_PER_SLOT` times (default 3, each narrower than the last). After that the slot becomes `defaulted` with the most common interpretation, and the agent says so in `run_notes`.
- `SAFETY_MAX_ROUNDS` (default 8) is a backstop for bugs, not part of the design intent; both limits are configurable, so the loop can be made more persistent without code changes.
- Termination argument (for the interview): every round either resolves a slot or increments a per-slot ask counter, and there are at most two blocking slots, so the worst case is bounded.

**Design notes**
- Resume contract: `graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": tid}})`. The same `thread_id` must be reused, which is what the checkpointer is for.
- `interrupt()` re-executes the node from the top on resume, so nothing with side effects goes before it. `clarify` is deliberately tiny for this reason.
- The prompt for `assess_clarity` states: ask only when readings differ in search outcome; use context before asking ("Bangalore" → India; "PM at a bank" → product or project is still ambiguous); never ask about non-blocking slots.
- A clear request must **skip** the pause entirely.
- Example, "Engineer, Texas": one pause with one question (role type: Software / Civil / Mechanical / Electrical / Other / No preference). Texas is read as the whole state and logged. Reply "software" → clear after 1 round.

**Internal-flow checks**
- Print `graph.get_graph().draw_mermaid()` and compare against Section 2.1.
- Stream with `stream_mode="updates"` and confirm the node order: `intake → assess_clarity → clarify → assess_clarity → … → plan_search`.
- At each pause, `graph.get_state(config).next == ("clarify",)` and `.tasks[0].interrupts[0].value` holds the round number and questions.
- After each resume, `qa_log` grows by exactly the number of questions asked, `clarify_rounds` increments, and the printed slot table shows what changed.
- Metrics to assert in tests: total questions asked, rounds used, and that no (slot, question text) pair appears twice.
- Use a **fake chat model** with scripted slot outputs so routing is deterministic.

**Scenario tests (scripted fake LLM + scripted answers)**

| Input and replies | Expected |
|---|---|
| "Data Analyst, Bangalore" | 0 questions, straight to `plan_search` |
| "Engineer, Texas" → "software" | 1 round, 1 question; Texas assumption logged |
| "Engineer" (no location) → "software, Austin" | 1 round, 2 questions, both slots resolved from one reply |
| "Engineer, Texas" → "tech stuff" → "software" | 2 rounds; round 2 asks only about role, with narrower options |
| Reply volunteers extras: "software, remote" | Loop ends; `remote` captured and never asked |
| Reply "no preference" / "any" | Loop ends in that round; default and assumption logged |
| Off-topic replies repeatedly | After `MAX_ASKS_PER_SLOT` asks the slot is defaulted and logged |
| Role clear, location ambiguous ("Analyst, Springfield") | Only the location question is asked |
| Any scripted reply sequence (property test) | Always terminates within `SAFETY_MAX_ROUNDS` |

**Output checks (exit criteria)**
- [ ] Clear request → no pause, reaches `plan_search`.
- [ ] "Engineer, Texas" → pauses with the minimum questions, resumes, completes; `qa_log` populated.
- [ ] Every scenario row above passes offline.
- [ ] No resolved slot is ever re-asked; no identical question text is repeated.
- [ ] Resuming on a *different* `thread_id` does **not** continue the run (shows you understand checkpoints).

---

### Phase 4 — Plan, (optional) approve, fetch with tool calling, broaden loop *(Day 2, ~3.5 h)*

**Goal:** Turn a clear request into real, deduped, relevant postings; handle "too few" by broadening at most twice.

**Build**
- `plan_search`: structured `SearchPlan` — title variants (e.g. "Data Analyst", "Business Analyst", "Analytics Associate"), country code and `where` (resolved from the clarified location), `max_days_old=30`, `target_n`, `exclude_terms` (e.g. "intern" unless requested).
- `approve_plan` *(SHOULD)*: second `interrupt({"plan": plan})`; the user can approve or edit; the edited plan replaces `state.plan`. Gate it behind a config flag so the CLI and tests can skip it.
- `fetch_agent`: `llm.bind_tools([search_jobs])`, given the plan, asked to issue one call per title variant. **The model decides the calls**; `ToolNode` executes them; `collect` reads the artifacts.
- `collect`:
  1. Append the new postings, dedupe against the existing set.
  2. Relevance gate (deterministic, cheap): title shares meaningful tokens with the plan's title variants and is not in `exclude_terms`.
  3. Update `postings`, `api_total_count`, `fetch_errors`.
- `route_after_collect`: `len(postings) >= MIN_POSTINGS or retries >= 2` → analysis, else `broaden_search`.
- `broaden_search`: `retries += 1`, then relax **one step at a time**: (a) add title synonyms, (b) extend `max_days_old` 30 → 60 → 90, (c) widen the location (city → state/region → country). Log what changed to `run_notes`. Loop back to `fetch_agent`.

**Design notes**
- Reset the `messages` scratchpad at the start of each fetch round to avoid unbounded growth.
- Broadening changes the question being answered; the brief must state it ("widened from Pune to Maharashtra").
- Gating count uses the deterministic title match; the LLM-based relevance is *not* in this loop (cost, speed, repeatability).
- Cap total fetch at `MAX_N` so a huge market doesn't blow the budget.

**Internal-flow checks**
- Log each tool call (args, count returned, errors) — print in the CLI under `--verbose`.
- Force a thin market (`MIN_POSTINGS=500` in a test) and confirm exactly 2 broaden rounds, then continue.
- Inspect `run_notes` after a broadened run: each broadening step is described.
- Kill the network or use an invalid key: the run ends in a clean degraded result.

**Output checks**
- [ ] Clear request → ≥ `MIN_POSTINGS` deduped postings, no broaden.
- [ ] Niche request → 2 broadens max, then proceeds with the "limited data" note.
- [ ] Zero postings after retries → graceful no-data result (no crash, no invented brief).
- [ ] (If built) plan pause shows the plan; an edited title variant changes the actual tool calls.

---

### Phase 5 — Analysis: deterministic stats + parallel batch skill extraction *(Day 2, ~3 h)*

**Goal:** Produce `MarketStats` whose every figure is reproducible from the postings.

**Build**
- **Deterministic (pure Python, `stats.py`):**
  - Demand: `n_relevant`, `api_total`, `% posted in last 14 days`, top 10 employers by distinct postings.
  - Compensation: annualise, exclude predicted, trim outliers; `n_disclosed`, `disclosure_rate`, median, P25, P75, `n_predicted_excluded`. If `n_disclosed < 5`, return `None` stats with a flag instead of numbers.
- **LLM extraction via `Send`:**
  - `dispatch_batches` splits `postings` into chunks of `BATCH_SIZE` and returns `[Send("analyse_batch", {"batch": chunk}) ...]`.
  - `analyse_batch` (structured output → `BatchResult`): per posting, the list of explicit skills/tools/qualifications. Input to the LLM is compact: `id`, `title`, description truncated to ~600 chars. Prompt rules: extract only what is stated, no inference, short canonical names, no soft-skill filler.
  - Results flow into `batch_results` via the `operator.add` reducer.
- **`merge_analysis`:**
  1. Lowercase / strip / punctuation-normalise every skill.
  2. Apply a small alias dictionary (`postgres → postgresql`, `js → javascript`, `ms excel → excel`, `powerbi → power bi`, ...).
  3. One LLM "canonicalise" call over the remaining **distinct long-tail strings only** (structured mapping `raw → canonical`), cached.
  4. Count **once per posting** (`set` per posting), take the top 15 with `count` and `share = count / n_relevant`.
  5. Assemble `MarketStats`, including `outlook_signals` and `quality_flags` (e.g. "pay disclosed in only 14%", "descriptions are snippets").

**Design notes**
- If a batch fails or returns malformed output: retry once, then fall back to the secondary model, then skip that batch and add a warning (the stats note the reduced coverage). One bad batch must never kill the run.
- Always batch (even at ≤ 200) so the single code path is the tested path; the >200 case is the same code with more `Send` branches.

**Internal-flow checks**
- Fixture-driven test: 120 fixed postings → run analysis with a fake LLM → assert exact stats.
- Test the skill merge: input `["Postgres","PostgreSQL","postgres sql"]` in one posting → counted **once** as `postgresql`.
- Run with 300 postings and confirm 6 `analyse_batch` invocations (stream updates or trace) and the same result as a serial run.
- Hand-verify: pick 5 postings, compute median by hand/spreadsheet, compare with `stats.comp.median`.

**Output checks**
- [ ] Salary stats match an independent spreadsheet calculation on the same fixture.
- [ ] No skill share exceeds 100%; no skill counted twice for one posting.
- [ ] 300-posting run completes and all `batch_results` merged (sum of items = 300).
- [ ] Mixed hourly/annual/none salaries produce one currency and one period, plus a disclosure rate.

---

### Phase 6 — Structured brief, confidence, outlook, validation, rendering *(Day 2, ~3 h)*

**Goal:** A `MarketBrief` that is specific, internally consistent, and traceable.

**Build**
- `write_brief`: the model receives the **`MarketStats` JSON plus a handful of sample posting titles**, never raw postings, and returns the narrative parts via `with_structured_output(BriefDraft)`: `summary` (2–3 sentences), `insights[]`, `recommendations` (job title, salary band, top skills), `outlook` rating + one-line reason.
- **Code-owned parts:** `run_notes` is assembled by code from `qa_log`, `postings_analysed`, `retries`, assumptions, warnings; `evidence_ids` are attached by code from the supporting posting IDs.
- **Confidence tags (code-assigned, LLM cannot override):**

  | Level | Rule (default, configurable) |
  |---|---|
  | **High** | ≥ 30 postings behind the claim **and** consistent (skill share ≥ 30%, or salary dispersion P75/P25 ≤ 1.6) **and** no data-quality flag on that dimension |
  | **Medium** | 10–29 postings, or ≥ 30 with mixed evidence (high dispersion, predicted-salary exclusions, snippets-only text) |
  | **Low** | < 10 postings or a derived/directional claim |

  Justification to give: percentile and share estimates are unstable below ~30 observations; below ~10 they are anecdotal.
- **Hiring outlook (exactly one):** compute `outlook_signals` in code, then have the LLM pick a rating consistent with them and justify it in one line. Proposed signals, each scored in code: posting volume and freshness, employer competition (distinct employers vs. top-5 share), pay dispersion/premium, skill stringency. Thresholds are in `config.py`. A validator rejects a rating that contradicts the signal sum.
  *Honest limitation (put in the write-up):* there is no supply-side data, so "hard to fill" is a **demand-pressure proxy**, not a measured talent shortage.
- **Validators (post-LLM, before accepting):**
  - every `Insight.n_postings ≤ n_relevant`
  - recommended salary band within a tolerance of P25–P75
  - `top_skills` ⊆ `stats.skills`
  - outlook rating ∈ the three allowed values and consistent with signals
  - on failure: retry with the validation error appended to the prompt (max 2), then the fallback model, then a deterministic template brief from stats with a warning
- `render.py`: `MarketBrief → Markdown` with headings: Summary, Insights (table with confidence and n), Recommendations, Hiring outlook, Run notes. JSON is `brief.model_dump_json(indent=2)`.
- `finalize`: write both files to `outputs/<timestamp>/` and return them.

**Design notes**
- Thin-data policy: below `n_relevant < 10`, every insight is forced to Low and the summary leads with the caveat. Zero postings → "no brief possible" result with run notes, not a fabricated one.
- Currency: one currency per brief. If the user asked for another currency, convert with a static, dated rate table in config and log it as an assumption.

**Internal-flow checks**
- Unit-test validators with deliberately bad drafts (impossible n, invented skill, wrong outlook enum) and confirm retry → fallback → template path.
- Confirm that an LLM-supplied confidence value is overwritten by the code-computed one.
- Inspect that the LLM prompt contains stats, not raw postings (token count stays small).

**Output checks**
- [ ] Brief has all five sections; JSON validates against `MarketBrief`; Markdown renders cleanly.
- [ ] Every number in the Markdown appears in `stats` (write a script that extracts numbers and checks).
- [ ] Each insight lists `n_postings` and evidence IDs that exist in `postings`.
- [ ] Exactly one outlook value.

---

### Phase 7 — Edge-case hardening *(Day 3, ~2.5 h)*

**Goal:** Every item in Step 6 of the assessment has a defined behaviour and a test.

| Edge case | Expected behaviour | Test |
|---|---|---|
| > 200 postings | `Send` batches of 50, merged results, same output shape | 300-posting fixture, assert batch count |
| Niche role / small town | ≤ 2 broadens, proceed, brief says so, confidence Low/Medium | Fixture with 8 postings |
| Vague request | Pause with targeted questions | "Engineer, Texas" |
| Vague answer | "Any / no preference" ends the loop with a logged default; unparseable answers trigger a narrower re-ask, up to `MAX_ASKS_PER_SLOT`, then default + assumption logged | Fake answers "anything", "idk", off-topic text |
| Hourly vs annual vs none | Normalised to one period; disclosure rate reported; no-pay run omits pay claims | Mixed salary fixture; no-salary fixture |
| Predicted salaries | Excluded from "disclosed", counted in `n_predicted_excluded` | Fixture with `salary_is_predicted=1` |
| 429 / timeout / 5xx | Backoff retry; then degrade with a note | Mocked `httpx` failures |
| Invalid API key / API down | Clean "could not fetch data" result, no stack trace | Bad-key run |
| Malformed LLM output | Retry → fallback model → template | Fake model returning junk |
| Empty/garbage input ("", "asdf") | Pause with a clarifying question, or a polite refusal if unrecoverable | Direct tests |
| Non-English or unknown location | Clarify country; default noted | "Munchen" |

**Internal-flow checks:** run the whole table as `pytest tests/test_edge_cases.py` using fixtures and fake models; no network needed.

**Output checks**
- [ ] All edge-case tests green offline.
- [ ] A final manual run with real keys on 3 unusual inputs produces no traceback.

---

### Phase 8 — Minimal UI (Streamlit) + CLI *(Day 3, ~2 h)*

**Goal:** The smallest UI that shows the pause/resume clearly. No chat interface.

**Build — `app.py` (single page, ~100 lines)**
1. **Form:** role, location, optional seniority / remote / currency → **Run** button.
2. **Progress:** `st.status` listing nodes as they complete (from `stream_mode="updates"`).
3. **Pause panel:** when the stream yields `__interrupt__`, render each question with its options (`st.radio`, including *Other* with a text box and *No preference*) plus **Resume**. The panel can appear several times in one run, since the clarify loop may need more than one round; show the round number and the answers already given; on submit call `graph.stream(Command(resume=...), config)` with the same `thread_id`. If the plan-approval pause is built, show the plan as editable JSON with **Approve**.
4. **Result:** `st.markdown(brief_markdown)`, download buttons for JSON and Markdown, and an expander for run notes and the node trace.
- Keep `thread_id`, the interrupt payload, and the phase in `st.session_state`. Build the graph once with `@st.cache_resource` so the `MemorySaver` persists across reruns.
- `cli.py`: the same flow with `input()` for the pause, plus `--verbose` for the trace. This is what generates `samples/` and is the fallback for the live interview.

**Design notes**
- `MemorySaver` is in-process memory; fine for a demo and for the interview, and called out in the README as a limitation (a restart loses paused runs; use a SQLite/Postgres checkpointer in production).
- If you prefer FastAPI, the same flow works as two endpoints (`POST /run`, `POST /resume`); Streamlit is chosen only because it's the least code for a pause/resume demo.

**Internal-flow checks**
- Click through clear and ambiguous flows, including one that needs two clarify rounds; confirm the UI never re-runs the graph from scratch on resume (check the node trace: no repeated `intake`).
- Refresh the browser mid-pause: the state is lost (expected with `MemorySaver`; documented).

**Output checks**
- [ ] Clear request goes form → result with no pause UI.
- [ ] Ambiguous request shows the questions, accepts answers, and completes.
- [ ] Both downloads open correctly.

---

### Phase 9 — Samples, README, write-up, demo, submission *(Day 3, ~3 h)*

**Goal:** Deliverables a stranger can run and a reviewer can score.

**Build**
- `samples/clear_data_analyst_bangalore/` and `samples/ambiguous_engineer_texas/`, each with `brief.json`, `brief.md`, and `questions.json` (the second must contain the actual questions and answers).
- `README.md`: what it does · architecture diagram (Mermaid) · setup (`.env`, install) · run (CLI + Streamlit) · tests · config knobs · **known limitations** (snippet-only descriptions, demand-only outlook proxy, in-memory checkpointer, Adzuna coverage by country, FX table is static).
- **One-page write-up** (`WRITEUP.md`): Architecture · Human-in-the-loop · Failure modes (be candid) · What's next.
- **Demo (2–3 min):** (0:00–0:30) graph diagram and state; (0:30–1:15) pause/resume in code (`interrupt`, `Command`, checkpointer, `thread_id`); (1:15–2:00) tool + `Send` batches + confidence rules; (2:00–2:30) live run in the UI; (2:30–3:00) limits and next steps.
- Optional deploy: Streamlit Community Cloud with keys in app secrets; link in README.
- Git hygiene: meaningful commits per phase (`feat(graph): add clarify interrupt and resume`).

**Output checks**
- [ ] Fresh clone → `pip install -e .` → `.env` → `python -m scout.cli "Data Analyst" "Bangalore"` works.
- [ ] `pytest` green offline.
- [ ] `git log` readable; no secrets (`git grep -i "app_key\|api_key"` shows only `.env.example` placeholders).
- [ ] Repo is public; the assessment PDF is absent.

---

## 5. Cross-cutting verification

### 5.1 How to inspect the internal flow (use throughout)

| Question | Tool |
|---|---|
| Does the graph match the design? | `graph.get_graph().draw_mermaid()` |
| Which nodes ran, in what order? | `graph.stream(..., stream_mode="updates")` |
| Where is a paused run? | `graph.get_state(config).next` and `.tasks[0].interrupts` |
| What did the state look like at each step? | `graph.get_state_history(config)` |
| What did the model call / see? | Optional LangSmith tracing, or `--verbose` logging of tool args and prompt sizes |
| Are routers correct in isolation? | Pure-function unit tests on `route_after_clarity` / `route_after_collect` |

### 5.2 Master QA checklist (copy into your final review)

**Architecture & state**
- [ ] `StateGraph(ScoutState)` with a typed schema; reducers only where justified.
- [ ] Both routing decisions are conditional edges in the graph, not `if` statements in nodes.
- [ ] Both loops terminate: clarification via per-slot ask limits and a safety backstop (it asks only as long as real ambiguity remains), broadening via `retries` ≤ 2.
- [ ] Clarification asks the minimum: blocking slots only, batched in one pause, never repeated, stops as soon as clear.

**Human-in-the-loop**
- [ ] `interrupt()` used; `Command(resume=...)` resumes; `MemorySaver` compiled in; same `thread_id` reused.
- [ ] Clear request skips the pause; ambiguous one asks 1–3 targeted questions.
- [ ] Nothing with side effects precedes `interrupt()` in its node.

**Tool calling & data**
- [ ] `search_jobs` is a LangChain `@tool` bound to the model; the model chooses the calls.
- [ ] Dedupe verified; predicted salaries excluded; one currency and one period.
- [ ] API failures degrade gracefully.

**Output quality**
- [ ] Brief built through Pydantic models; JSON and Markdown both produced.
- [ ] Every number is traceable to `stats`; every insight has `n_postings` and evidence IDs.
- [ ] Confidence tags follow the written thresholds; exactly one outlook with a one-line reason.
- [ ] Run notes list questions, answers, postings analysed, assumptions, broadening, warnings.

**Deliverables**
- [ ] Public repo · README · `.env.example` · 2 samples · 1-page write-up · 2–3 min demo · (optional) live link.

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| LangGraph API drift (`interrupt`, `Send`) | Pin versions; verify signatures in Phase 0 with a 20-line toy graph |
| Adzuna snippets limit skill quality | State it plainly; confidence downgrade for skills when snippets only |
| Adzuna coverage varies by country/city | Country resolution in `plan_search`; broaden loop; document in README |
| LLM overclaims or invents skills | Extraction prompt "only what is stated"; validator `top_skills ⊆ stats.skills` |
| Running out of time | Cut order: Store memory → deploy → plan-approval pause → `Send` (use a simple loop) → UI (keep CLI). **Never cut:** pause/resume, checkpointer, both routers, tool, Pydantic brief, edge cases, samples |
| Cost | Cap `MAX_N`, batch 50, cache canonicalisation, use a small model for extraction and a stronger one for the brief |

---

## 7. Stretch: long-term memory (BONUS, only if everything above is green)

- Compile with `store=InMemoryStore()`; in `intake`, read `("prefs", user_id)` for `currency` and `country`; after a run, write back what the user confirmed. Skip the clarifying question if a stored preference answers it, and log "used saved preference: currency=INR" in `run_notes`.

---

## 8. Interview defence notes

- **Why a graph and not a ReAct loop?** Two explicit decisions and a human pause need deterministic control flow, inspectable state, and resumability; the LLM gets autonomy only inside the fetch step.
- **What does `interrupt()` actually do?** It raises a special signal, the checkpointer saves state, `invoke` returns with `__interrupt__`; `Command(resume=value)` on the same thread re-enters the node and `interrupt()` returns `value`. Code before it runs twice.
- **How do you decide when to stop asking?** Slot-based: only role and location block the search. Once both are resolved (or the user says "no preference", or a slot has used its allowed asks), the router sends the run on. Code, not the LLM, decides what to ask, so the question count is predictable and testable.
- **Why not let the LLM compute the median?** LLMs are unreliable at arithmetic over hundreds of rows and unauditable; code is reproducible and testable.
- **Why batch at 50?** Extraction accuracy and context safety; `Send` gives parallelism, and the reducer merges branch outputs safely.
- **Where does it fail?** Snippet-only text, demand-only outlook proxy, static FX, in-memory checkpointer, title-token relevance gate misses odd titles. Say these before you are asked.

---

## 9. Definition of done

The agent runs from a fresh clone, completes the clear sample straight through, pauses and resumes correctly on the ambiguous sample, survives every row of the edge-case table offline, produces briefs where every number can be traced to the postings, and you can explain every node, edge, and state field without opening the code.
