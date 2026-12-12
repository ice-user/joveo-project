"""intake: turn the raw request into role, location and optional details."""

import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from .. import prompts
from ..config import COUNTRY_CURRENCY
from ..llm import LLMError
from ..memory import read_prefs, write_prefs
from ..safety.sanitize import clean_text, wrap_data
from ..schemas import ParsedRequest
from ..state import ScoutState
from . import Deps


def split_request(raw: str) -> tuple[str, str]:
    """Plain fallback when the model is unavailable: "Role, Place" or "Role in Place"."""
    parts = re.split(r",|\s+in\s+", raw, maxsplit=1, flags=re.IGNORECASE)
    return parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""


def country_code(value: str) -> str:
    code = (value or "").strip().lower()
    code = "gb" if code == "uk" else code
    return code if code in COUNTRY_CURRENCY else ""


def make_intake(deps: Deps):
    def intake(state: ScoutState, config: RunnableConfig, runtime: Runtime) -> dict:
        """Reads raw_request and stored preferences. Writes the parsed request and counters.

        Why: every later node works from typed fields, and the country code must come from an
        allowlist before it can reach an API URL.
        """
        raw = clean_text(state.get("raw_request", ""), 500)
        try:
            parsed = deps.llm.structured(ParsedRequest, [
                SystemMessage(prompts.INTAKE_SYSTEM),
                HumanMessage(wrap_data("request_data", {"request": raw})),
            ])
        except LLMError:
            role, location = split_request(raw)
            parsed = ParsedRequest(
                role=role, location=location, country_code="", seniority="", work_mode="any",
                currency="", preferred_currency="", preferred_country="",
            )

        user_id = config.get("configurable", {}).get("user_id", "local")
        write_prefs(runtime.store, user_id,
                    currency=parsed.preferred_currency, default_country=parsed.preferred_country)
        prefs = read_prefs(runtime.store, user_id)

        assumptions = []
        country = country_code(parsed.country_code)
        location = clean_text(parsed.location, 100)
        if not country and not location and prefs.get("default_country"):
            country = prefs["default_country"]
            assumptions.append(f"No location given: used your saved default country ({country.upper()}).")

        currency = COUNTRY_CURRENCY.get(country, "")
        wanted = (parsed.currency or prefs.get("currency", "")).upper()
        if wanted and currency and wanted != currency:
            assumptions.append(
                f"You asked for pay in {wanted}; no currency conversion is done, so figures are in {currency}."
            )

        return {
            "role": clean_text(parsed.role, 120),
            "location": location,
            "country": country,
            "seniority": clean_text(parsed.seniority, 40) or None,
            "work_mode": parsed.work_mode,
            "currency": currency,
            "assumptions": assumptions,
            "clarify_rounds": 0,
            "broaden_attempts": 0,
            "api_calls_used": 0,
        }

    return intake
