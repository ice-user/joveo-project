"""assess_request (decides whether to ask) and ask_user (pauses the graph to ask)."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .. import prompts
from ..config import COUNTRY_CURRENCY
from ..llm import LLMError
from ..safety.sanitize import clean_text, wrap_data
from ..schemas import ClarityAssessment
from ..state import ScoutState
from . import Deps
from .intake import country_code

MAX_CLARIFY_ROUNDS = 2
MAX_QUESTIONS = 3
MAX_ANSWER_LENGTH = 300


def make_assess_request(deps: Deps):
    def assess_request(state: ScoutState) -> dict:
        """Reads the parsed request and answers so far. Writes is_clear, pending_questions and refined fields.

        Why: questions are generated here, not in ask_user, because ask_user re-runs on resume.
        """
        rounds = state.get("clarify_rounds", 0)
        request = {
            "original_request": clean_text(state.get("raw_request"), 500),
            "role": state.get("role", ""),
            "location": state.get("location", ""),
            "country_code": state.get("country", ""),
            "seniority": state.get("seniority") or "",
            "work_mode": state.get("work_mode", "any"),
            "answers_so_far": state.get("clarifications", []),
        }
        try:
            result = deps.llm.structured(ClarityAssessment, [
                SystemMessage(prompts.ASSESS_SYSTEM.format(countries=", ".join(sorted(COUNTRY_CURRENCY)))),
                HumanMessage(wrap_data("request_data", request)),
            ])
            role = clean_text(result.role, 120) or state.get("role", "")
            location = clean_text(result.location, 100) or state.get("location", "")
            # A country the model names but Adzuna does not cover must not fall back to the old one.
            country = country_code(result.country_code) if result.country_code.strip() else state.get("country", "")
            seniority = clean_text(result.seniority, 40) or state.get("seniority")
            work_mode = result.work_mode
            is_clear = result.is_clear
            questions = [clean_text(q, 250) for q in result.questions if q.strip()][:MAX_QUESTIONS]
        except LLMError:
            role, location, country = state.get("role", ""), state.get("location", ""), state.get("country", "")
            seniority, work_mode = state.get("seniority"), state.get("work_mode", "any")
            is_clear, questions = bool(role and country), []

        # Rules the model cannot override.
        if not role or not country:
            is_clear = False
        if not is_clear and not questions:
            if not role:
                questions.append("Which job role should I research?")
            if not country:
                questions.append("Which city and country should I search? (for example: Austin, US)")
            if not questions:
                questions.append("Could you make the role or location more specific?")

        update = {
            "role": role, "location": location, "country": country, "seniority": seniority,
            "work_mode": work_mode, "currency": COUNTRY_CURRENCY.get(country, ""),
        }
        if is_clear:
            return {**update, "is_clear": True, "pending_questions": []}
        if rounds < MAX_CLARIFY_ROUNDS:
            return {**update, "is_clear": False, "pending_questions": questions}

        # Asked twice already: stop asking, choose a default and say so.
        assumptions = []
        if not role:
            update["role"] = role = clean_text(state.get("raw_request"), 120) or "Software Engineer"
            assumptions.append(f"The role stayed unclear: searched for '{role}'.")
        if not country and not location:
            country = "us"
            update["country"], update["currency"] = country, "USD"
            update["location"] = location = "United States"
            assumptions.append("No location was given: searched the whole United States.")
        elif not country:
            assumptions.append(f"'{location}' is not in a country Adzuna covers, so no postings were searched.")
        if country or not assumptions:
            place = location or country.upper()
            assumptions.append(f"Proceeded with a default after two rounds of questions: '{role}' in {place}.")
        return {**update, "is_clear": True, "pending_questions": [], "assumptions": assumptions}

    return assess_request


def parse_answers(resume_value: object, count: int) -> list[str]:
    """Accept {"answers": [...]}, a list or a single string; return exactly count short strings."""
    if isinstance(resume_value, dict):
        resume_value = resume_value.get("answers", [])
    if isinstance(resume_value, str):
        resume_value = [resume_value]
    if not isinstance(resume_value, list):
        resume_value = []
    answers = [clean_text(a, MAX_ANSWER_LENGTH) for a in resume_value[:count]]
    return answers + [""] * (count - len(answers))


def ask_user(state: ScoutState) -> dict:
    """Reads pending_questions. Writes clarifications and clarify_rounds.

    Why: this is the human-in-the-loop pause. Nothing with side effects may come before interrupt(),
    because LangGraph runs this node again from the top when the graph is resumed.
    """
    questions = state["pending_questions"]
    resume_value = interrupt({"type": "clarify", "questions": questions})
    round_number = state.get("clarify_rounds", 0) + 1
    answers = parse_answers(resume_value, len(questions))
    return {
        "clarifications": [
            {"question": q, "answer": a, "round": round_number} for q, a in zip(questions, answers)
        ],
        "clarify_rounds": round_number,
        "pending_questions": [],
    }
