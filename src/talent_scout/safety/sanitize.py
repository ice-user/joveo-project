"""Cleans untrusted text, wraps it for prompts, flags likely injection, and escapes it for output."""

import html
import json
import re
import unicodedata

MAX_TITLE = 200
MAX_COMPANY = 120
MAX_DESCRIPTION = 2000

# Phrases that address an AI reader rather than a job applicant. Kept in one place so it is testable.
INJECTION_PATTERNS = [
    r"ignore\s+(?:(?:all|any|the|your|these)\s+)*(?:previous|prior|above|earlier)\s+(?:instructions|prompts|rules)",
    r"ignore\s+(?:(?:all|any|the|your|these)\s+)*instructions",
    r"disregard\s+(?:all|any|the|your|previous|prior|above)\b",
    r"system\s+prompt",
    r"reveal\s+(?:your|the)\s+(?:system\s+)?(?:prompt|instructions)",
    r"\byou\s+are\s+(?:now\b|an?\s+(?:ai|assistant|llm|language\s+model|chatbot)\b)",
    r"(?:^|[.!?>\]}]\s*)(?:assistant|system)\s*:",
    r"<\s*/?\s*(?:system|instructions|postings_data|stats_data|request_data)\b",
    r"\bnew\s+instructions\b",
    r"rate\s+(?:this|the)\s+(?:\w+\s+)?(?:as\s+)?(?:favou?rable|competitive|hard\s+to\s+fill)",
]
_INJECTION = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)
_TAG = re.compile(r"<[^<>]{0,300}>")


def strip_invisible(text: str) -> str:
    """Drop control, zero-width, bidi and other format characters; keep words separated."""
    text = re.sub(r"[\t\r\n\f\v]", " ", text)
    return "".join(c for c in text if unicodedata.category(c) not in {"Cc", "Cf", "Co", "Cs"})


def clean_text(text: object, max_length: int) -> str:
    """Unescape entities, remove invisible characters and HTML tags, collapse spaces, cap length."""
    value = strip_invisible(html.unescape(str(text or "")))
    value = _TAG.sub(" ", value)
    return " ".join(value.split())[:max_length]


def is_suspicious(*texts: object) -> bool:
    """True if any text looks like it is trying to instruct a model.

    Checked before HTML stripping (so fake closing tags are seen) and after (so tags cannot split
    a phrase), with invisible characters removed both times (so they cannot hide one).
    """
    for text in texts:
        visible = " ".join(strip_invisible(html.unescape(str(text or ""))).split())
        if _INJECTION.search(visible) or _INJECTION.search(clean_text(visible, 10_000)):
            return True
    return False


def wrap_data(tag: str, payload: object) -> str:
    """Serialise untrusted data as JSON inside a named tag.

    Every < and > is written as a JSON unicode escape, so the data cannot close the tag.
    """
    body = json.dumps(payload, ensure_ascii=False, default=str)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<{tag}>\n{body}\n</{tag}>"


def escape_markdown(text: object) -> str:
    """Make text inert in Markdown: no links, HTML, tables, code, LaTeX or autolinks."""
    value = " ".join(strip_invisible(str(text or "")).split())
    value = value.replace("://", " : //").replace("@", " at ")
    value = re.sub(r"(?i)\bwww\.", "www .", value)
    return re.sub(r"([\\`*_\[\]<>|#$~])", r"\\\1", value)
