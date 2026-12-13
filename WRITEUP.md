# Talent Market Scout Agent — Technical Write-Up

## Architecture

The agent is built as an explicit LangGraph `StateGraph` (`src/graph.py`) backed by a single typed `AgentState(TypedDict)` and Pydantic v2 schemas (`src/state.py`). Separating raw intake fields (`role`, `location`, `seniority`, `work_mode`, `currency`), search execution artifacts (`search_plan`, deduplicated `postings`, `retry_count`), intermediate `batch_analyses`, and the final `MarketBrief` keeps every stage inspectable and debuggable.

All control-flow decisions live in graph conditional edges rather than hidden inside prompt loops:
- `route_after_intake`: routes directly to `search` when `is_clear` is `True`, or pauses in `clarify` otherwise.
- `route_after_search`: loops back to `search` to broaden title variants, geographic scope, and `days_old` (30 → 60 → 90) when fewer than 10 deduplicated postings are collected and `retry_count < 2`; once ≥ 10 postings are gathered or 2 retries are exhausted, execution advances to `analyse`.

Tool calling is decoupled via `@tool` (`search_adzuna_jobs` in `src/tools.py`) bound to the Groq model, with deterministic pagination capping (max 5 pages / 250 jobs), credential-redacted error handling, and `(title, company)` + `id` deduplication. To ensure numerical traceability, `analyse_node` chunks postings into batches of `40` for LLM extraction and then computes exact medians, middle-50% quartiles (`p25`–`p75`), employer counts, and confidence thresholds (`High >= 25`, `Medium 8–24`, `Low < 8`) deterministically in Python inside `brief_node`.

## Human-in-the-Loop

Human-in-the-loop clarification is implemented in `clarify_node` (`src/nodes.py`) using LangGraph's `interrupt()` primitive paired with a `MemorySaver` checkpointer (`thread_id` per run). When `intake_node` flags an ambiguous request—such as `"Engineer, Texas"`, where both engineering discipline and city/state scope are unclear—the graph suspends before planning a search and surfaces 1–3 targeted questions to the Streamlit UI (`app.py`) or CLI (`src/graph.py`).

When the user submits an answer, the caller invokes the same `thread_id` with `Command(resume=user_reply)`. `clarify_node` resumes from the exact checkpoint, merges the reply with the original request via `RefinedExtraction`, sets `is_clear=True`, and records explicit assumptions if the user gave a vague reply (e.g., `"anything is fine"` defaults `"Engineer"` to `"Software Engineer"`). This guarantees the agent never traps the user in repeated clarification loops.

## Failure Modes

1. **LLM JSON validation and TPM limits**: On dense 40-posting batches, Groq models can hit tokens-per-minute caps or `json_validate_failed` errors. We mitigate this with compact pipe-delimited batch formatting, automatic fallback models (`openai/gpt-oss-120b` → `openai/gpt-oss-20b`), and a boundary-safe deterministic Python fallback (`_deterministic_batch_fallback`) so runs degrade gracefully without crashing.
2. **Sparse or unstandardized compensation**: Many Adzuna listings omit `salary_min`/`salary_max`, and Adzuna snippets sometimes truncate descriptions before listing secondary skills. Our briefs surface exact disclosure percentages and `Low` confidence tags rather than extrapolating missing pay.
3. **Broad geographic queries**: State- or country-wide searches can mix distinct local labor markets (e.g., Austin vs. rural Texas), inflating apparent supply or salary variance.

## What's Next

With additional time, three high-leverage upgrades fit naturally onto this graph:
1. **Parallel batch analysis**: Replace sequential batch loops in `analyse_node` with LangGraph's `Send` API so large posting sets (> 200 jobs) analyze concurrently.
2. **Search-plan approval gate**: Add an optional second `interrupt()` after drafting `SearchPlan` so Customer Success Managers can approve or tweak title variants before querying Adzuna.
3. **Cross-session memory**: Attach a LangGraph `Store` keyed by user/workspace to remember preferred reporting currency, target locations, and confidence thresholds across runs.
