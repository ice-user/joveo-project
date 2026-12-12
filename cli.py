"""Terminal interface: python cli.py "Data Analyst" "Bangalore"."""

import argparse
import json
import logging
import re
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from talent_scout.config import ConfigError, load_settings
from talent_scout.graph import build_app, run_config
from talent_scout.nodes.brief import save_outputs


def _ask(prompt: str) -> str:
    try:
        answer = input(prompt)
    except EOFError:
        answer = ""
    if not sys.stdin.isatty():
        print(answer)  # keep piped answers visible in the output
    return answer


def _resume_value(payload: dict, exchange: list[str]) -> dict:
    """Turn one interrupt payload into the answer to send back."""
    if payload["type"] == "approve_plan":
        print("\nSearch plan:\n" + json.dumps(payload["plan"], indent=2))
        text = _ask('Press Enter to approve, or type edits as JSON (e.g. {"where": "Pune"}): ').strip()
        if not text:
            exchange.append("Search plan approved.")
            return {"approved": True}
        try:
            edits = json.loads(text)
        except json.JSONDecodeError:
            print("That is not valid JSON; keeping the plan.")
            return {"approved": True}
        exchange.append(f"Search plan edited: {text}")
        return {"edits": edits}

    answers = []
    for question in payload["questions"]:
        print(f"\n{question}")
        answers.append(_ask("> "))
        exchange.append(f"**Agent:** {question}\n\n**You:** {answers[-1] or '(no answer)'}")
    return {"answers": answers}


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent market brief for a role and location.")
    parser.add_argument("request", nargs="+", help='e.g. "Data Analyst" "Bangalore"')
    parser.add_argument("--out", type=Path, help="folder for brief.json, brief.md and transcript.md")
    parser.add_argument("--approve-plan", action="store_true", help="pause to review the search plan")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    logging.getLogger("talent_scout").setLevel(logging.INFO)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    request = ", ".join(args.request)
    graph = build_app(settings, plan_approval=args.approve_plan)
    config = run_config(str(uuid.uuid4()))
    exchange: list[str] = []

    try:
        result = graph.invoke({"raw_request": request}, config)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            result = graph.invoke(Command(resume=_resume_value(payload, exchange)), config)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    slug = re.sub(r"[^a-z0-9]+", "_", request.lower()).strip("_")[:60] or "brief"
    out_dir = args.out or Path("runs") / slug
    save_outputs(result["brief"], result["brief_markdown"], out_dir)
    transcript = [f"# Transcript", f"**Request:** {request}",
                  *(exchange or ["No questions were asked: the request was clear."])]
    (out_dir / "transcript.md").write_text("\n\n".join(transcript) + "\n", encoding="utf-8")

    print("\n" + result["brief_markdown"])
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
