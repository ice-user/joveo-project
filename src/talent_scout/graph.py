"""The graph: nodes, edges, the routers and the checkpointer.

    START -> intake -> assess_request -(unclear)-> ask_user -> assess_request
    assess_request -(clear)-> plan_search -> [approve_plan] -> fetch_agent <-> tools
    fetch_agent -> collect_postings -(too few)-> broaden_search -> fetch_agent
    collect_postings -> fan_out -> analyse_batch (xN) -> compute_stats -> write_brief -> render_markdown
"""

import threading
from functools import partial

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore

from . import schemas
from .config import Settings
from .llm import build_llm_client
from .nodes import Deps
from .nodes.analyse import dispatch_batches, fan_out, make_analyse_batch
from .nodes.brief import make_write_brief, render_markdown
from .nodes.clarify import ask_user, make_assess_request
from .nodes.fetch import broaden_search, make_collect_postings, make_fetch_agent
from .nodes.intake import make_intake
from .nodes.plan import approve_plan, make_plan_search
from .nodes.stats import make_compute_stats
from .state import ScoutState
from .tools.adzuna import AdzunaClient, make_search_tool

# Pydantic types kept in state. The checkpointer only restores types on this list.
STATE_TYPES = [schemas.SearchPlan, schemas.BatchResult, schemas.MarketStats, schemas.MarketBrief]

# One checkpointer per store, created once: rebuilding a graph with the same store
# (as app.py does for its two modes) must not orphan threads paused in the old graph.
_CHECKPOINTERS: dict[int, tuple[object, InMemorySaver]] = {}
_CHECKPOINTER_LOCK = threading.Lock()


def _shared_checkpointer(store) -> InMemorySaver:
    key = id(store) if store is not None else 0
    with _CHECKPOINTER_LOCK:
        cached = _CHECKPOINTERS.get(key)
        if cached is not None and cached[0] is store:
            return cached[1]
        allowed = [(t.__module__, t.__name__) for t in STATE_TYPES]
        saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
        _CHECKPOINTERS[key] = (store, saver)
        return saver


def route_after_assess(state: ScoutState) -> str:
    return "plan_search" if state.get("is_clear") else "ask_user"


def route_after_fetch(state: ScoutState) -> str:
    messages = state.get("fetch_messages") or []
    last = messages[-1] if messages else None
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "collect_postings"


def route_after_collect(state: ScoutState, *, min_postings: int, max_retries: int, max_calls: int) -> str:
    """Broaden while there are too few postings, retries remain, budget remains and search can work."""
    auth_failed = any(e.startswith("auth_error") for e in state.get("fetch_errors", []))
    too_few = len(state.get("postings", [])) < min_postings
    can_retry = state.get("broaden_attempts", 0) < max_retries and state.get("api_calls_used", 0) < max_calls
    return "broaden_search" if too_few and can_retry and state.get("country") and not auth_failed else "fan_out"


def build_graph(deps: Deps, *, plan_approval: bool = False, checkpointer=None, store=None):
    """Assemble and compile the graph. Dependencies are passed in so tests can fake them."""
    settings = deps.settings
    graph = StateGraph(ScoutState)
    graph.add_node("intake", make_intake(deps))
    graph.add_node("assess_request", make_assess_request(deps))
    graph.add_node("ask_user", ask_user)
    graph.add_node("plan_search", make_plan_search(deps))
    graph.add_node("fetch_agent", make_fetch_agent(deps))
    graph.add_node("tools", ToolNode([deps.search_tool], messages_key="fetch_messages"))
    graph.add_node("collect_postings", make_collect_postings(deps))
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("fan_out", fan_out)
    graph.add_node("analyse_batch", make_analyse_batch(deps))
    graph.add_node("compute_stats", make_compute_stats(deps))
    graph.add_node("write_brief", make_write_brief(deps))
    graph.add_node("render_markdown", render_markdown)
    if plan_approval:
        graph.add_node("approve_plan", approve_plan)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_request")
    graph.add_conditional_edges("assess_request", route_after_assess, ["ask_user", "plan_search"])
    graph.add_edge("ask_user", "assess_request")
    if plan_approval:
        graph.add_edge("plan_search", "approve_plan")
        graph.add_edge("approve_plan", "fetch_agent")
    else:
        graph.add_edge("plan_search", "fetch_agent")
    graph.add_conditional_edges("fetch_agent", route_after_fetch, ["tools", "collect_postings"])
    graph.add_edge("tools", "fetch_agent")
    router = partial(route_after_collect, min_postings=settings.min_postings,
                     max_retries=settings.max_broaden_retries, max_calls=settings.max_api_calls)
    graph.add_conditional_edges("collect_postings", router, ["broaden_search", "fan_out"])
    graph.add_edge("broaden_search", "fetch_agent")
    graph.add_conditional_edges("fan_out", dispatch_batches, ["analyse_batch", "compute_stats"])
    graph.add_edge("analyse_batch", "compute_stats")
    graph.add_edge("compute_stats", "write_brief")
    graph.add_edge("write_brief", "render_markdown")
    graph.add_edge("render_markdown", END)

    if checkpointer is None:
        checkpointer = _shared_checkpointer(store)
    return graph.compile(checkpointer=checkpointer, store=store if store is not None else InMemoryStore())


def build_app(settings: Settings, *, plan_approval: bool = False, store=None, checkpointer=None):
    """The graph wired to the real model and the real Adzuna client."""
    client = AdzunaClient(settings.adzuna_id, settings.adzuna_key)
    deps = Deps(settings=settings, llm=build_llm_client(settings), search_tool=make_search_tool(client, settings))
    return build_graph(deps, plan_approval=plan_approval, store=store, checkpointer=checkpointer)


def run_config(thread_id: str, user_id: str = "local") -> dict:
    """Same thread_id = same paused run. max_concurrency limits parallel model calls."""
    return {
        "configurable": {"thread_id": thread_id, "user_id": user_id},
        "recursion_limit": 100,
        "max_concurrency": 4,
    }
