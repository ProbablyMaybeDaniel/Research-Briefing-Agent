import argparse
import json
import sys

from critic import critique_briefing_report, enrich_saved_output_with_critic
from memory import find_saved_session, load_dotenv_file, load_sessions, save_session_output
from planner import generate_plan
from searcher import search_sub_questions
from synthesizer import synthesize_briefing_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a structured research briefing.")
    parser.add_argument("question", nargs="+", help="Research question to investigate.")
    return parser


def run_research_pipeline(research_question: str) -> dict:
    plan = generate_plan(research_question)
    sub_questions = plan["sub_questions"]
    search_results = search_sub_questions(sub_questions)
    briefing = synthesize_briefing_report(research_question, sub_questions, search_results)
    critic = critique_briefing_report(research_question, briefing, search_results)

    return {
        "research_question": research_question,
        "plan": {"sub_questions": sub_questions},
        "research": {"search_results": search_results},
        "briefing": briefing,
        "critic": critic,
    }


def main(argv: list[str] | None = None) -> int:
    load_dotenv_file()
    parser = build_parser()
    args = parser.parse_args(argv)

    research_question = " ".join(args.question).strip()
    if not research_question:
        print("Research question cannot be empty.", file=sys.stderr)
        return 1

    try:
        sessions = load_sessions()
        output = find_saved_session(sessions, research_question)
        if output is None:
            output = run_research_pipeline(research_question)
        else:
            output = enrich_saved_output_with_critic(output, research_question)
        save_session_output(sessions, research_question, output)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())