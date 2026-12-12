<div align="center">

# Talent Market Scout

**A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20Send-1c3c3c)](https://docs.langchain.com/oss/python/langgraph/overview)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2%20Structured%20Output-e92063)](https://docs.pydantic.dev/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-100%20passed%20offline-2ea44f)](#-tests)

*Demand · Annualised Pay · Canonicalised Skills · Deterministic Hiring Outlook · JSON + Markdown Briefs*

</div>

---

## Live Preview

<div align="center">
  <img src="docs/assets/hitl-demo.gif" alt="Talent Market Scout CLI human-in-the-loop pause and resume demo" width="840" />
</div>

> **Core design principle:** **Python computes every number from real Adzuna `/search` postings; the LLM only parses intent, chooses search queries, extracts skills, and writes prose.** Every figure in the final `brief.json` and `brief.md` is verified against computed statistics before output.

---

## What It Produces

| Dimension | What the brief answers |
|---|---|
| **Demand & Volume** | Relevant posting count, recency breakdown (`0–7d`, `8–30d`, `31–60d`, `>60d`), 14-day freshness share, and top hiring employers |
| **Compensation** | Annualised median and middle 50% (P25–P75) in one currency, plus salary disclosure share (Adzuna predicted salaries excluded) |
| **Skills** | Most-requested skills counted once per posting, verified against posting text, with spelling variants merged (`Postgres` → `PostgreSQL`) |
| **Hiring Outlook** | Exactly one of **Favourable** / **Competitive** / **Hard to fill**, with a one-line explanation and justified **High / Medium / Low** confidence tags |

---

## Architecture & Graph Flow

<div align="center">
  <img src="docs/assets/graph-flow.gif" alt="LangGraph execution flow animation" width="860" />
</div>

<details>
<summary><strong>View Mermaid Graph & Module Map</strong></summary>

```mermaid
flowchart TD
    START([request]) --> intake --> assess[assess_request]
    assess -- unclear --> ask[ask_user: interrupt] --> assess
    assess -- clear --> plan[plan_search]
    plan -. optional .-> approve[approve_plan: interrupt] -.-> agent
    plan --> agent[fetch_agent]
    agent -- tool calls --> tools[search_jobs] --> agent
    agent -- done --> collect[collect_postings]
    collect -- too few, retries left --> broaden[broaden_search] --> agent
    collect -- enough --> fan[fan_out]
    fan -- one Send per 40 postings --> batch[analyse_batch x N]
    batch --> stats[compute_stats] --> write[write_brief] --> render[render_markdown] --> END([brief])
```

| Path | Responsibility |
|---|---|
| `src/talent_scout/graph.py` | `StateGraph`, nodes, conditional routers, `InMemorySaver` checkpointer, `InMemoryStore` |
| `src/talent_scout/state.py` | Typed `ScoutState` schema and reducers (`merge_postings`, `add_messages`, `operator.add`) |
| `src/talent_scout/nodes/` | One file per stage (`intake`, `clarify`, `plan`, `fetch`, `analyse`, `stats`, `brief`) |
| `src/talent_scout/tools/adzuna.py` | `@tool search_jobs` (`content_and_artifact`), HTTP client, retries, redaction, 12-call budget |
| `src/talent_scout/safety/` | Untrusted text sanitisation, prompt-injection heuristics, and numeric prose verification |
| `src/talent_scout/data/skill_aliases.json` | Canonical skill alias map (edit to merge additional variants) |
| `cli.py` & `app.py` | Terminal CLI and Streamlit Web UI, both handling pause & resume on the same `thread_id` |

</details>

---

## Quickstart & Running the Demo

### 1. Setup (Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

*(On macOS/Linux use `source .venv/bin/activate` and `cp .env.example .env`.)*

### 2. Configure `.env`

Fill in `.env` in the project root (the app reads only the `.env` in your current working directory):

- **`ADZUNA_APP_ID`** & **`ADZUNA_APP_KEY`** — free developer key from [developer.adzuna.com](https://developer.adzuna.com).
- **`ANTHROPIC_API_KEY`** — from [platform.claude.com](https://platform.claude.com) (default provider).
  - To use OpenAI or Gemini instead, set `LLM_PROVIDER=openai` or `google`, set the matching API key (`OPENAI_API_KEY` / `GOOGLE_API_KEY`), and update `LLM_MODEL` / `LLM_FALLBACK_MODEL`.

### 3. Run the Agent (CLI or Streamlit Web UI)

```powershell
# Clear request — runs straight through with no pause
python cli.py "Data Analyst" "Bangalore"

# Ambiguous request — pauses with 1–3 clarifying questions + optional plan approval
python cli.py "Engineer" "Texas" --approve-plan --out samples/ambiguous_engineer_texas

# Interactive Web UI (handles both pauses + JSON/Markdown downloads)
streamlit run app.py
```

The CLI saves `brief.json`, `brief.md`, and `transcript.md` under `runs/` (or the path passed to `--out`).

---

## Human-in-the-Loop Pause & Resume

- **`ask_user`** calls `interrupt()`. LangGraph checkpoints state under the run's `thread_id` and returns `__interrupt__` to the caller.
- The caller resumes on the **same** `thread_id` with `Command(resume={"answers": [...]})`, which becomes the return value of `interrupt()`.
- Because LangGraph replays the interrupted node from the top on resume, **zero side effects run before `interrupt()`** — questions are generated earlier in `assess_request` and stored in state.
- Vague answers are re-asked at most once (2 rounds max); after that, the agent chooses a sensible default and logs it under **Assumptions**.
- **`approve_plan`** (optional via `--approve-plan` or the UI checkbox) adds a second pause so users can edit job titles, location, or date range before spending API calls.

---

## Confidence, Outlook & Security

<details>
<summary><strong>Confidence & Hiring Outlook Rules (Deterministic)</strong></summary>

Both confidence ceilings and the hiring outlook rating are decided in Python. The model may suggest a confidence tag, but code can only lower it.

| Confidence | Rule (`n` = postings behind the insight) |
|---|---|
| **High** | `n >= 30` and consistent: pay `IQR / median <= 0.5`; skill in `>= 25%` of postings |
| **Medium** | `10 <= n <= 29`, or `n >= 30` with mixed/spread evidence |
| **Low** | `n < 10`, `< 5` usable salaries for pay, or `0` skills extracted |

| Outlook | Rule (checked in order) |
|---|---|
| **Hard to fill** | Fewer than `MIN_POSTINGS` (25) even after widening the search |
| **Competitive** | At least 40% posted in the last 14 days, and top 3 employers hold `< 50%` |
| **Favourable** | Everything else |

**Pay normalisation:** Adzuna's predicted salaries are excluded. Pay period is inferred from currency-specific bands in `nodes/stats.py` (USD: `<200` hourly, `1,000–20,000` monthly, `20,000–2,000,000` annual). Figures between bands (e.g. day rates) are excluded and counted.

</details>

<details>
<summary><strong>Prompt-Injection & Credential Security</strong></summary>

Job ads are untrusted third-party text, so the pipeline enforces defense in depth:

- Only `fetch_agent` has a tool (`search_jobs`), and via `content_and_artifact` it sees only counts and cleaned titles — never full descriptions.
- The API host is hardcoded to `api.adzuna.com`; no URL from a posting is ever fetched.
- Posting text is stripped of HTML and invisible characters, length-capped, and wrapped as JSON with `<` and `>` escaped inside `<postings_data>`.
- Postings matching injection heuristics count toward demand but never reach an LLM, and their employer names are withheld.
- Extracted skills are kept only if they literally appear in that posting's text; figures in prose must match computed stats or the draft is retried once and then replaced by a deterministic template.
- Rendered Markdown escapes all dynamic text and emits no live links or raw HTML.
- Keys are excluded from `Settings.__repr__`, redacted from errors, and `httpx`/`httpcore` loggers are silenced.

</details>

<details>
<summary><strong>Known Limitations</strong></summary>

- Adzuna returns **truncated descriptions**, so skill counts are a lower bound.
- Each query reads at most 5 pages within a 12-request budget: a **sample**, not the full market.
- Coverage and salary disclosure vary by country, and only Adzuna-supported countries are covered.
- **No currency conversion** — pay is reported in the country's native currency.
- Pay-period bands can misclassify unusual figures; day rates are excluded.
- The title relevance filter matches title tokens only (so `"Data Entry Clerk"` passes for `"Data Analyst"`).
- Skills outside `skill_aliases.json` are counted under the ad's wording.
- Work mode (remote/hybrid) is not filtered because Adzuna has no filter for it.
- The outlook rubric measures posting volume, freshness, and employer spread — not candidate supply.
- The checkpointer (`InMemorySaver`) and preference store (`InMemoryStore`) are **in memory**; restarting clears paused runs and saved preferences.

</details>

---

## Tests

```powershell
pytest -v
```

**100 tests pass completely offline** (no network or API keys required — HTTP is mocked with `respx` and LLM calls use a scripted LangChain fake).

Before pushing, verify zero keys are tracked:

```powershell
git grep -nE "app_key=|sk-ant-|ADZUNA_APP_KEY=.+" -- . ':!docs' ':!README.md'
```
