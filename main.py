import argparse
import json
import sys

from critic import critique_briefing_report, enrich_saved_output_with_critic
from memory import find_saved_session, load_dotenv_file, load_sessions, save_session_output
from planner import generate_plan
from searcher import search_sub_questions
from synthesizer import synthesize_briefing_report

try:
    from rich.console import Console
    from rich.json import JSON
    from rich.panel import Panel
    from rich.table import Table
except ImportError:  # pragma: no cover - fallback for environments without rich installed yet
    Console = None
    JSON = None
    Panel = None
    Table = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a structured research briefing.")
    parser.add_argument("question", nargs="+", help="Research question to investigate.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of rich terminal output.")
    return parser


def render_output(output: dict, *, as_json: bool) -> None:
    if as_json or Console is None or JSON is None or Panel is None or Table is None:
        print(json.dumps(output, indent=2))
        return

    console = Console()
    briefing = output.get("briefing", {})
    critic = output.get("critic", {})
    research = output.get("research", {})
    search_results = research.get("search_results", [])

    console.print(Panel.fit(
        briefing.get("title", "Research Briefing"),
        title="Report",
        border_style="cyan",
    ))

    summary = briefing.get("summary", "No summary available.")
    console.print(Panel(summary, title="Summary", border_style="green"))

    sections = briefing.get("sections", [])
    if isinstance(sections, list) and sections:
        section_table = Table(title="Findings by Sub-Question")
        section_table.add_column("Sub-Question", style="bold")
        section_table.add_column("Insight")
        for section in sections:
            if not isinstance(section, dict):
                continue
            section_table.add_row(
                str(section.get("sub_question", "")),
                str(section.get("insight", "")),
            )
        console.print(section_table)

    critic_table = Table(title="Confidence Review")
    critic_table.add_column("Metric", style="bold")
    critic_table.add_column("Value")
    critic_table.add_row("Confidence", str(critic.get("confidence", "n/a")))
    critic_table.add_row("Gaps", "\n".join(critic.get("gaps", [])) or "None")
    critic_table.add_row(
        "Unverified Claims",
        "\n".join(critic.get("unverified_claims", [])) or "None",
    )
    console.print(critic_table)

    search_table = Table(title="Evidence Overview")
    search_table.add_column("Sub-Question", style="bold")
    search_table.add_column("Sources")
    search_table.add_column("Status")
    for item in search_results:
        if not isinstance(item, dict):
            continue
        results = item.get("results", [])
        status = "ok" if results else "limited"
        search_table.add_row(
            str(item.get("sub_question", "")),
            str(len(results) if isinstance(results, list) else 0),
            status,
        )
    console.print(search_table)

    console.print(Panel(JSON.from_data(output), title="Full JSON", border_style="white"))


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
        if Console is not None:
            Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
        else:
            print(exc, file=sys.stderr)
        return 1

    render_output(output, as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())