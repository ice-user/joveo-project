"""Loads .env into a frozen Settings object. The only place keys are read from."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Countries the Adzuna search endpoint covers, with the currency its salaries use.
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

_KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GOOGLE_API_KEY"}


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """All runtime settings. Secrets are excluded from repr so they cannot be printed by accident."""

    adzuna_id: str = field(default="", repr=False)
    adzuna_key: str = field(default="", repr=False)
    llm_api_key: str = field(default="", repr=False)
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    llm_fallback_model: str = "claude-haiku-5-5"
    llm_temperature: float | None = None
    target_postings: int = 100
    min_postings: int = 25
    max_broaden_retries: int = 2
    max_api_calls: int = 12
    debug: bool = False


def _int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}")
    return value


def _load_env_file() -> None:
    """Load .env from the folder the app is run in, never one found in a parent folder."""
    path = Path.cwd() / ".env"
    if not path.is_file():
        return
    # Some Windows editors and PowerShell redirects save UTF-16.
    utf16 = path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff")
    load_dotenv(path, encoding="utf-16" if utf16 else "utf-8-sig")


def load_settings(require_keys: bool = True) -> Settings:
    """Read .env and the environment. With require_keys, fail early if a key is missing."""
    _load_env_file()
    provider = os.getenv("LLM_PROVIDER", "anthropic").split("#")[0].strip().lower() or "anthropic"
    if provider not in _KEY_NAMES:
        raise ConfigError("LLM_PROVIDER must be anthropic, openai or google")

    is_anthropic = provider == "anthropic"
    model = os.getenv("LLM_MODEL", "").strip() or ("claude-sonnet-5-5" if is_anthropic else "")
    fallback = os.getenv("LLM_FALLBACK_MODEL", "").strip() or ("claude-haiku-5-5" if is_anthropic else "")
    temperature = os.getenv("LLM_TEMPERATURE", "").strip()
    try:
        temperature = float(temperature) if temperature else None
    except ValueError as exc:
        raise ConfigError("LLM_TEMPERATURE must be a number between 0 and 2 or empty") from exc
    if temperature is not None and (not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0):
        raise ConfigError("LLM_TEMPERATURE must be between 0 and 2 or empty")

    settings = Settings(
        adzuna_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        llm_api_key=os.getenv(_KEY_NAMES[provider], "").strip(),
        llm_provider=provider,
        llm_model=model,
        llm_fallback_model=fallback,
        llm_temperature=temperature,
        target_postings=_int("TARGET_POSTINGS", 100, minimum=1),
        min_postings=_int("MIN_POSTINGS", 25, minimum=1),
        max_broaden_retries=_int("MAX_BROADEN_RETRIES", 2, minimum=0),
        max_api_calls=_int("MAX_API_CALLS_PER_RUN", 12, minimum=1),
        debug=os.getenv("DEBUG", "").strip() == "1",
    )
    if settings.min_postings > settings.target_postings:
        raise ConfigError(
            f"MIN_POSTINGS ({settings.min_postings}) must not exceed TARGET_POSTINGS ({settings.target_postings})"
        )
    # Lazy import: tools.adzuna imports this module, so it cannot be imported at top level.
    from .tools.adzuna import RESERVED_CALLS_PER_RETRY

    if settings.max_api_calls <= RESERVED_CALLS_PER_RETRY * settings.max_broaden_retries:
        raise ConfigError(
            f"MAX_API_CALLS_PER_RUN ({settings.max_api_calls}) must exceed "
            f"{RESERVED_CALLS_PER_RETRY} x MAX_BROADEN_RETRIES ({settings.max_broaden_retries}): "
            "every broaden round reserves that many calls, so the first fetch would get a zero allowance."
        )
    if require_keys:
        required = {
            "ADZUNA_APP_ID": settings.adzuna_id,
            "ADZUNA_APP_KEY": settings.adzuna_key,
            _KEY_NAMES[provider]: settings.llm_api_key,
            "LLM_MODEL": settings.llm_model,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ConfigError(f"Missing settings: {', '.join(missing)}. Copy .env.example to .env and fill them in.")
    return settings
