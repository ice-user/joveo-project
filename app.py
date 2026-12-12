"""Streamlit UI: streamlit run app.py. Handles both pauses on the same thread_id."""

import uuid

import streamlit as st
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from talent_scout.config import ConfigError, load_settings
from talent_scout.graph import build_app, run_config
from talent_scout.safety.sanitize import escape_markdown


def _graph(plan_approval: bool):
    """Keep one graph per mode, sharing one preference store across both."""
    if "store" not in st.session_state:
        st.session_state.store = InMemoryStore()
    key = f"graph_{plan_approval}"
    if key not in st.session_state:
        st.session_state[key] = build_app(load_settings(), plan_approval=plan_approval, store=st.session_state.store)
    return st.session_state[key]


def _advance(payload) -> None:
    """Start or resume the current run and remember the result."""
    st.session_state.result = None  # a stale brief from an earlier run must not flash up again
    graph = _graph(st.session_state.plan_approval)
    with st.spinner("Working..."):
        try:
            st.session_state.result = graph.invoke(payload, run_config(st.session_state.thread_id))
        except ConfigError as exc:
            st.session_state.result = None
            st.error(str(exc))
        except Exception as exc:  # show a message instead of a traceback; details may hold URLs
            st.session_state.result = None
            st.error(f"The run failed: {type(exc).__name__}")


def _show_questions(questions: list[str]) -> None:
    st.subheader("A quick question first")
    with st.form(f"clarify_{st.session_state.turn}"):
        answers = [
            st.text_input(escape_markdown(q), key=f"answer_{st.session_state.turn}_{i}")
            for i, q in enumerate(questions)
        ]
        if st.form_submit_button("Submit"):
            st.session_state.turn += 1
            _advance(Command(resume={"answers": answers}))
            st.rerun()


def _show_plan(plan: dict) -> None:
    st.subheader("Check the search plan")
    with st.form("plan"):
        titles = st.text_input("Job titles (comma separated)", ", ".join(plan["title_variants"]))
        where = st.text_input("Place (empty = whole country)", plan["where"])
        days = st.number_input("Posted within (days)", 1, 365, plan["max_days_old"])
        if st.form_submit_button("Approve and search"):
            edits = {
                "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                "where": where.strip(),
                "max_days_old": int(days),
            }
            unchanged = all(edits[k] == plan[k] for k in edits)
            _advance(Command(resume={"approved": True} if unchanged else {"edits": edits}))
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout")
    st.title("Talent Market Scout")
    try:
        load_settings()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()

    with st.form("request"):
        request = st.text_input("Role and location", placeholder="Data Analyst, Bangalore", max_chars=500)
        approval = st.checkbox("Let me review the search plan before searching")
        if st.form_submit_button("Run") and request.strip():
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.plan_approval = approval
            st.session_state.turn = 0
            _advance({"raw_request": request})

    result = st.session_state.get("result")
    if not result:
        return
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if payload["type"] == "approve_plan":
            _show_plan(payload["plan"])
        else:
            _show_questions(payload["questions"])
        return
    if "brief" not in result or "brief_markdown" not in result:
        return
    st.download_button("Download JSON", result["brief"].model_dump_json(indent=2), "brief.json", "application/json")
    st.download_button("Download Markdown", result["brief_markdown"], "brief.md", "text/markdown")
    st.markdown(result["brief_markdown"], unsafe_allow_html=False)


main()
