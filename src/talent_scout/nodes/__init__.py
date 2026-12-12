"""Graph nodes. Each factory takes Deps and returns a node function."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..config import Settings
from ..llm import LLMClient


@dataclass
class Deps:
    """What nodes need from outside the state. Injected so tests can replace any of it."""

    settings: Settings
    llm: LLMClient
    search_tool: object
    now: Callable[[], datetime] = field(default=lambda: datetime.now(timezone.utc))
