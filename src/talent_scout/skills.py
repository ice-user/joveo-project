"""Skill names: merge spelling variants and check that a skill appears in a text."""

import json
import re
from functools import lru_cache
from pathlib import Path

ALIAS_FILE = Path(__file__).parent / "data" / "skill_aliases.json"
MAX_SKILL_LENGTH = 40
MAX_SKILL_WORDS = 4


def _key(text: str) -> str:
    """Lowercase and strip punctuation, keeping the characters that distinguish C++, C# and .NET."""
    value = re.sub(r"[^a-z0-9+#./ ]+", " ", text.lower())
    return " ".join(value.split()).strip("/ ").rstrip(".")


class SkillBook:
    """Alias lookup built from the data file. Add a variant there to merge it."""

    def __init__(self, aliases: dict[str, list[str]]):
        self.aliases = aliases
        self.lookup = {_key(v): name for name, variants in aliases.items() for v in [name, *variants]}

    def canonical(self, skill: str) -> str:
        """The display name for a skill, or "" if it is not a plausible skill (too long, empty)."""
        cleaned = " ".join(str(skill).split()).strip(" ,;:-")
        key = _key(cleaned)
        if not key:
            return ""
        if key in self.lookup:
            return self.lookup[key]
        if len(cleaned) > MAX_SKILL_LENGTH or len(cleaned.split()) > MAX_SKILL_WORDS:
            return ""
        return cleaned

    def appears_in(self, canonical: str, original: str, text: str) -> bool:
        """Whole-word match of the skill, its original spelling or any alias."""
        terms = {original.strip(), canonical, *self.aliases.get(canonical, [])}
        for term in terms:
            if not term:
                continue
            # A one-letter skill such as R must match in capitals and not be part of "R&D".
            flags = 0 if len(term) == 1 else re.IGNORECASE
            if len(term) == 1:
                term = term.upper()
            pattern = rf"(?<![A-Za-z0-9+#&]){re.escape(term)}(?![A-Za-z0-9+#&])"
            if re.search(pattern, text, flags):
                return True
        return False


@lru_cache(maxsize=1)
def default_skill_book() -> SkillBook:
    return SkillBook(json.loads(ALIAS_FILE.read_text(encoding="utf-8")))
