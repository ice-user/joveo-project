"""Adzuna /search: HTTP client, posting normalisation, the search_jobs tool and its call budget.

Only the raw /search endpoint is used. The host is fixed here, so neither the model nor a posting
can choose where a request goes.
"""

import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Annotated

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from ..config import COUNTRY_CURRENCY, Settings
from ..safety.sanitize import (
    MAX_COMPANY, MAX_DESCRIPTION, MAX_TITLE, clean_text, is_suspicious,
)
from ..state import merge_postings

log = logging.getLogger("talent_scout.adzuna")

# httpx logs the full request URL, which contains the key. Keep its loggers quiet.
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

BASE_URL = "https://api.adzuna.com"
MAX_ATTEMPTS = 3
MAX_PAGE = 5
MAX_PER_PAGE = 50
RESERVED_CALLS_PER_RETRY = 2
_CREDENTIAL = re.compile(r"(app_(?:id|key))=[^&\s'\"]+", re.IGNORECASE)


def redact(text: object, secrets: tuple[str, ...] = ()) -> str:
    """Remove API credentials from any message before it is stored or logged."""
    value = _CREDENTIAL.sub(r"\1=***", str(text))
    for secret in secrets:
        if secret:
            value = value.replace(secret, "***")
    return value


class _Retryable(Exception):
    def __init__(self, code: str, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


class _ClientError(Exception):
    """A 4xx other than 429: retrying would only repeat the same mistake."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class SearchResult:
    """Outcome of one search. Errors are returned, never raised."""

    data: dict
    api_calls: int
    error: str = ""
    message: str = ""


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, http: httpx.Client | None = None, sleep=time.sleep):
        self._app_id = app_id
        self._app_key = app_key
        self._http = http or httpx.Client(timeout=httpx.Timeout(10, connect=5))
        self._sleep = sleep
        self._backoff = wait_random_exponential(multiplier=1, max=10)

    def _wait(self, retry_state: RetryCallState) -> float:
        """Honour Retry-After when the server sends it, else exponential backoff with jitter."""
        error = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(error, _Retryable) and error.retry_after is not None:
            return min(error.retry_after, 30.0)
        return self._backoff(retry_state)

    def _request(self, url: str, params: dict) -> dict:
        try:
            response = self._http.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise _Retryable("timeout", "request timed out") from exc
        except httpx.HTTPError as exc:
            raise _Retryable("network_error", redact(exc, self._secrets)) from exc
        status = response.status_code
        if status == 429 or status >= 500:
            header = response.headers.get("retry-after", "")
            retry_after = float(header) if header.isdigit() else None
            code = "rate_limited" if status == 429 else "server_error"
            raise _Retryable(code, f"HTTP {status}", retry_after)
        if 400 <= status < 500:
            code = "auth_error" if status in (401, 403) else "bad_request"
            raise _ClientError(code, f"HTTP {status}")
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("unexpected response shape")
        return data

    @property
    def _secrets(self) -> tuple[str, str]:
        return (self._app_id, self._app_key)

    def search(self, country: str, page: int, query: dict, max_attempts: int = MAX_ATTEMPTS) -> SearchResult:
        """GET one page. Every attempt, including retries, counts as an API call."""
        url = f"{BASE_URL}/v1/api/jobs/{country}/search/{page}"
        params = {"app_id": self._app_id, "app_key": self._app_key, "content-type": "application/json", **query}
        attempts = 0
        try:
            for attempt in Retrying(
                stop=stop_after_attempt(max(1, max_attempts)),
                wait=self._wait,
                retry=retry_if_exception_type(_Retryable),
                sleep=self._sleep,
                reraise=True,
            ):
                with attempt:
                    attempts += 1
                    data = self._request(url, params)
            return SearchResult(data=data, api_calls=attempts)
        except _Retryable as exc:
            return self._failure(exc.code, str(exc), attempts)
        except _ClientError as exc:
            return self._failure(exc.code, str(exc), attempts)
        except ValueError:
            return self._failure("bad_response", "response was not valid JSON", attempts)

    def _failure(self, code: str, message: str, attempts: int) -> SearchResult:
        message = redact(message, self._secrets)
        log.warning("adzuna search failed: %s (%s) after %d attempt(s)", code, message, attempts)
        return SearchResult(data={}, api_calls=attempts, error=code, message=message)


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def normalise_posting(raw: dict) -> dict | None:
    """Turn one Adzuna result into our flat, sanitised shape. Returns None if it is unusable."""
    if not isinstance(raw, dict):
        return None
    company = raw.get("company") if isinstance(raw.get("company"), dict) else {}
    location = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    category = raw.get("category") if isinstance(raw.get("category"), dict) else {}
    identifier = clean_text(raw.get("id"), 64)
    title = clean_text(raw.get("title"), MAX_TITLE)
    if not identifier or not title:
        return None
    return {
        "id": identifier,
        "title": title,
        "company": clean_text(company.get("display_name"), MAX_COMPANY),
        "location": clean_text(location.get("display_name"), MAX_COMPANY),
        "area": [clean_text(a, MAX_COMPANY) for a in location["area"]]
                if isinstance(location.get("area"), list) else [],
        "created": clean_text(raw.get("created"), 10),
        "description": clean_text(raw.get("description"), MAX_DESCRIPTION),
        "salary_min": _number(raw.get("salary_min")),
        "salary_max": _number(raw.get("salary_max")),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")),
        "contract_time": clean_text(raw.get("contract_time"), 40),
        "contract_type": clean_text(raw.get("contract_type"), 40),
        "category": clean_text(category.get("label"), MAX_COMPANY),
        "redirect_url": clean_text(raw.get("redirect_url"), 500),
        "flagged": is_suspicious(
            raw.get("title"), company.get("display_name"), location.get("display_name"), raw.get("description")
        ),
    }


def round_artifacts(state: dict) -> list[dict]:
    """Artifacts of the tool calls made since the last collect_postings."""
    return [
        m.artifact for m in state.get("fetch_messages", [])
        if isinstance(m, ToolMessage) and isinstance(m.artifact, dict)
    ]


def calls_used(state: dict) -> int:
    return state.get("api_calls_used", 0) + sum(a.get("api_calls", 0) for a in round_artifacts(state))


def round_allowance(state: dict, settings: Settings) -> int:
    """API calls still allowed in this round.

    Some budget is held back for each broaden retry, so the first round cannot use it all.
    """
    retries_left = max(0, settings.max_broaden_retries - state.get("broaden_attempts", 0))
    reserve = RESERVED_CALLS_PER_RETRY * retries_left
    return max(0, settings.max_api_calls - reserve - calls_used(state))


def _call_share(state: dict, tool_call_id: str, settings: Settings) -> int:
    """Split the remaining allowance between tool calls made in the same turn, which run in parallel."""
    remaining = round_allowance(state, settings)
    for message in reversed(state.get("fetch_messages", [])):
        if isinstance(message, AIMessage) and message.tool_calls:
            ids = [c["id"] for c in message.tool_calls]
            if tool_call_id in ids:
                share, extra = divmod(remaining, len(ids))
                return share + (1 if ids.index(tool_call_id) < extra else 0)
    return remaining


def make_search_tool(client: AdzunaClient, settings: Settings):
    """Build the search_jobs tool around a client."""

    @tool("search_jobs", response_format="content_and_artifact")
    def search_jobs(
        what: str,
        country: str,
        where: str = "",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
        title_only: bool = False,
        state: Annotated[dict, InjectedState] = None,
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ):
        """Search job postings. Returns counts and a few titles, not the postings themselves.

        Args:
            what: job title or keywords.
            country: two-letter country code.
            where: town, city or region; empty for the whole country.
            page: result page, 1 to 5.
            results_per_page: 1 to 50.
            max_days_old: only postings newer than this.
            title_only: match the keywords in the job title only.
        """
        state = state or {}
        plan = state.get("search_plan")
        if plan is not None:
            # The place and date range are the approved plan's, not the model's to change.
            country, where, max_days_old = plan.country, plan.where, plan.max_days_old
        what = clean_text(what, 120)
        where = clean_text(where, 100)
        page = min(max(int(page), 1), MAX_PAGE)
        per_page = min(max(int(results_per_page), 1), MAX_PER_PAGE)
        max_days_old = min(max(int(max_days_old), 1), 365)
        params = {"what": what, "where": where, "country": country, "page": page, "max_days_old": max_days_old}
        artifact = {"query": what, "params": params, "postings": [], "api_calls": 0, "error": "", "message": ""}

        if country not in COUNTRY_CURRENCY or not what:
            artifact["error"] = "invalid_arguments"
            return {"error": "invalid_arguments"}, artifact
        allowance = _call_share(state, tool_call_id, settings)
        if allowance < 1:
            artifact["error"] = "budget_exhausted"
            return {"error": "budget_exhausted", "advice": "stop searching"}, artifact

        query = {"results_per_page": per_page, "max_days_old": max_days_old}
        query["title_only" if title_only else "what"] = what
        if where:
            query["where"] = where
        log.info("search_jobs %s", params)
        result = client.search(country, page, query, max_attempts=min(MAX_ATTEMPTS, allowance))
        artifact["api_calls"] = result.api_calls
        if result.error:
            artifact["error"], artifact["message"] = result.error, result.message
            return {"error": result.error}, artifact

        rows = result.data.get("results")
        rows = rows if isinstance(rows, list) else []
        postings = [p for p in map(normalise_posting, rows) if p]
        artifact["postings"] = postings
        artifact["received"] = len(rows)

        seen = list(state.get("postings", []))
        for earlier in round_artifacts(state):
            seen = merge_postings(seen, earlier.get("postings"))
        new_unique = len(merge_postings(seen, postings)) - len(seen)
        content = {
            "fetched": len(rows),
            "new_unique": new_unique,
            "total_available": result.data.get("count", 0),
            "sample_titles": [p["title"][:80] for p in postings if not p["flagged"]][:10],
        }
        return content, artifact

    return search_jobs
