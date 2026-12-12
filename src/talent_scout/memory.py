"""Long-term user preferences in a LangGraph Store. Only allowlisted fields with allowlisted values."""

from langgraph.store.base import BaseStore

from .config import COUNTRY_CURRENCY

PREF_KEY = "preferences"


def _namespace(user_id: str) -> tuple[str, str]:
    return ("prefs", user_id)


def _valid(prefs: dict) -> dict:
    clean = {}
    country = str(prefs.get("default_country", "")).lower()
    currency = str(prefs.get("currency", "")).upper()
    if country in COUNTRY_CURRENCY:
        clean["default_country"] = country
    if currency in COUNTRY_CURRENCY.values():
        clean["currency"] = currency
    return clean


def read_prefs(store: BaseStore | None, user_id: str) -> dict:
    if store is None:
        return {}
    item = store.get(_namespace(user_id), PREF_KEY)
    return _valid(item.value) if item else {}


def write_prefs(store: BaseStore | None, user_id: str, **updates: str) -> None:
    """Merge validated updates into the stored preferences. Never pass posting text here."""
    if store is None:
        return
    merged = {**read_prefs(store, user_id), **_valid(updates)}
    if merged:
        store.put(_namespace(user_id), PREF_KEY, merged)
