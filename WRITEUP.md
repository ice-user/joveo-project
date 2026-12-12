# Talent Market Scout: write-up

## Shape and state

One `StateGraph` with a typed state. The design rule is that every number must trace to real postings, which splits
the work: **the model chooses queries, extracts skills and writes sentences; Python filters, counts, computes pay,
sets confidence and rates the outlook.**

State has four groups: the request, the clarification history, the search (plan, budget, postings) and the output.
Lists that several steps add to have reducers. `postings` has a custom one that dedupes by Adzuna id and then by
title, company and location. `batch_results` accumulates because parallel `Send` workers write it at once.

Full posting text goes from the tool straight into state as the tool's *artifact*, so the model that holds the tool
never reads a description.

> TODO(human): why did you choose LangGraph, and this state shape, over a plain script or a single prompt?

## Where it pauses

`ask_user` (required when the request is ambiguous) and `approve_plan` (optional). Both only call `interrupt()` and
validate the reply, because the node re-runs on resume. The checkpointer keeps the run under its `thread_id`;
`Command(resume=...)` continues it. Two rounds of questions at most, then a default that is written into the brief.

## Choices that differ from the build spec

| Choice | Reason |
|---|---|
| Outlook rating is computed in code; the model writes only the reason | Posting text then cannot move the rating |
| Structured output uses `method="json_schema"` | LangChain's Anthropic default forces a tool call, which Claude Sonnet 5.5 rejects |
| No temperature is sent unless `LLM_TEMPERATURE` is set | Claude 5.x rejects non-default values |
| USD monthly pay starts at 1,000, not 200 | 200 to 1,000 is more likely a day rate |
| Part of the call budget is reserved for broadening | Otherwise the first round could use all 12 calls |

## Confidence thresholds

n >= 30 is the usual point where a median stops swinging much with one new posting; under 10 it is mostly noise.
The consistency tests (pay spread, skill share) stop a large but scattered sample being called High.

> TODO(human): are these the right cut-offs for the markets you care about?

## Failure modes, honestly

- A thin or badly covered market gives a brief that is correct but weak; it says so and tags everything Low.
- If the model is down mid-run, the search uses the plan's titles and the brief comes from a template. If it is
  down at the start, the agent asks the user for the country.
- Skills can be under-counted: snippets are truncated, and a failed batch is skipped (and reported).
- A cleverly worded injection could pass the pattern list. It still cannot call a tool, change a number or add a
  skill that is not in the ad, but it could influence which real skill the model picks out.
- The number check matches values, not meaning: a real figure attached to the wrong claim would pass.

## Next

Persistent checkpointer (SQLite or Postgres), a labelled set of postings to measure skill-extraction accuracy,
salary outlier handling, more than one job source, and deployment.

> TODO(human): what would you do first, and why?
