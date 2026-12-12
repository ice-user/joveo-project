# Talent Market Scout

A human-in-the-loop [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) agent that turns a hiring
request ("Data Analyst, Bangalore") into an evidence-backed talent market brief:

- **Demand:** relevant postings, how recent they are, who is hiring
- **Pay:** median and middle 50% in one currency, per year, plus the share of postings that disclose pay
- **Skills:** the most requested ones, counted once per posting, spelling variants merged
- **Outlook:** Favourable / Competitive / Hard to fill, with a one-line reason

The output is `brief.json` (from Pydantic models) and `brief.md`. **Python computes every number from the postings;
the model only extracts skills and writes prose.** Data comes from the raw Adzuna `/search` endpoint.

## How it works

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

| Path | What is in it |
|---|---|
| `src/talent_scout/graph.py` | Nodes, edges, the routers, the checkpointer |
| `src/talent_scout/state.py` | Graph state and reducers |
| `src/talent_scout/nodes/` | One file per stage; each node says what it reads, writes and why |
| `src/talent_scout/tools/adzuna.py` | The `search_jobs` tool, HTTP client, retries, call budget |
| `src/talent_scout/safety/` | Cleaning, delimiting and checking untrusted text |
| `src/talent_scout/data/skill_aliases.json` | Skill spelling variants. Edit to merge more |

## Setup

Needs Python 3.11 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

On macOS or Linux use `source .venv/bin/activate` and `cp`.

Then fill in `.env` (the app reads only the one in the folder you run it from):

- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: free account at [developer.adzuna.com](https://developer.adzuna.com).
  Check your account's rate limits.
- `ANTHROPIC_API_KEY` from the [Claude Console](https://platform.claude.com). To use another provider set
  `LLM_PROVIDER=openai` or `google`, the matching key, and `LLM_MODEL` (and clear `LLM_FALLBACK_MODEL` or change it).

## Run

```powershell
python cli.py "Data Analyst" "Bangalore"
python cli.py "Engineer" "Texas" --approve-plan --out samples/my_run
streamlit run app.py
```

The CLI saves `brief.json`, `brief.md` and `transcript.md` under `runs/` unless you pass `--out`.

## How pausing and resuming works

`ask_user` calls `interrupt()`. LangGraph saves the state in the checkpointer under the run's `thread_id` and returns
`__interrupt__` to the caller. The caller resumes with `Command(resume={"answers": [...]})` on the **same**
`thread_id`, and the answers become the return value of `interrupt()`.

LangGraph runs the interrupted node again from the top on resume, so nothing comes before `interrupt()` in that node.
Questions are generated earlier, in `assess_request`, and stored in state.

A vague answer is re-asked once. After two rounds the agent picks a default (for "Texas", the whole state) and lists
it under Assumptions.

## Confidence and outlook rules

Both are decided in code. The model may suggest a confidence tag, but code can only lower it.

| Confidence | Rule (n = postings behind the insight) |
|---|---|
| High | n >= 30 and consistent: pay IQR / median <= 0.5; skill in >= 25% of postings |
| Medium | n 10 to 29, or n >= 30 but not consistent |
| Low | n < 10, or fewer than 5 salaries for pay |

| Outlook | Rule, checked in order |
|---|---|
| Hard to fill | Fewer than `MIN_POSTINGS` (25) even after widening the search |
| Competitive | At least 40% posted in the last 14 days, and the top 3 employers hold under half |
| Favourable | Everything else |

**Pay:** Adzuna's predicted salaries are excluded. The period is detected from the size of the figure, with
per-currency bands in `nodes/stats.py` (USD: under 200 is hourly, 1,000 to 20,000 monthly, 20,000 up to 2,000,000
annual). Figures between bands are excluded and counted.

## Security

Job ads are written by anyone, so all posting text is treated as hostile.

- Only `fetch_agent` has a tool, and it sees counts and cleaned titles, never descriptions.
- The host is fixed to `api.adzuna.com`. No URL from a posting is fetched.
- Posting text is stripped of HTML and invisible characters, length-capped, and sent as JSON with `<` and `>`
  escaped inside `<postings_data>`, so it cannot close the block.
- Postings that match injection patterns count towards demand but are never sent to a model, and their employer
  names are withheld.
- A skill is kept only if it appears in that posting's text. Figures in the prose must match computed values, or
  the draft is retried once and then replaced by a template.
- The rendered Markdown escapes all dynamic text and contains no links or HTML.
- Keys come only from `.env`, are redacted from errors, and the `httpx` request log (which holds the key in the
  URL) is silenced. Full prompts are logged only with `DEBUG=1`.

The pattern list is a heuristic and will not catch every attack. The other layers are there for what it misses.

## Tests

```powershell
pytest
```

No network and no keys needed: HTTP is mocked with `respx` and the model is a scripted LangChain fake.

Before pushing, check that no keys were committed. This should print nothing:

```powershell
git grep -nE "app_key=|sk-ant-|ADZUNA_APP_KEY=.+" -- . ':!docs' ':!README.md'
```

## Known limitations

- Adzuna returns **truncated descriptions**, so skill counts are a lower bound.
- Each query reads at most 5 pages within a budget of 12 requests: a **sample**, not the whole market.
- Coverage and salary disclosure vary a lot by country, and only Adzuna's countries are supported.
- **No currency conversion.** Pay is in the country's currency.
- The pay-period bands can misclassify unusual figures. Day rates are excluded.
- The relevance filter only compares title words, so "Data Entry Clerk" passes for "Data Analyst".
- Skills outside the alias file are counted under the ad's own spelling, so some variants stay separate.
- Work mode (remote/hybrid) is not filtered; Adzuna has no filter for it.
- The outlook rubric uses posting volume, freshness and employer spread. It knows nothing about candidate supply.
- The checkpointer and preference store are **in memory**: restarting loses paused runs and saved preferences.
