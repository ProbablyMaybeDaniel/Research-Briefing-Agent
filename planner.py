import json

from llm_client import call_model_with_retries, validate_question_field, validate_string_list


PLAN_TEMPLATE = {
    "research_question": "<repeat the user's research question exactly>",
    "sub_questions": [
        "<focused sub-question 1>",
        "<focused sub-question 2>",
        "<focused sub-question 3>",
    ],
}


def build_planning_prompt(
    research_question: str,
    retry_feedback: str | None = None,
    previous_response: str | None = None,
) -> str:
    prompt_lines = [
        "You are a research planning assistant.",
        "Return exactly one valid JSON object and nothing else.",
        "Do not include markdown, code fences, commentary, bullet lists, or prose outside the JSON object.",
        "Use double quotes for every JSON key and string value.",
        "Follow this JSON template exactly and keep the same top-level keys:",
        json.dumps(PLAN_TEMPLATE, indent=2),
        f'Research question: "{research_question}"',
        "Requirements:",
        "1. Set research_question to the user's question exactly.",
        "2. sub_questions must contain 3 to 4 focused research questions.",
        "3. Each sub-question should explore a distinct angle of the topic.",
        "4. Output valid JSON only.",
    ]

    if retry_feedback:
        prompt_lines.extend(
            [
                "Previous response was invalid.",
                f"Validation error: {retry_feedback}",
            ]
        )

    if previous_response:
        prompt_lines.extend(
            [
                "Previous invalid response:",
                previous_response,
                "Fix the JSON and return only the corrected JSON object.",
            ]
        )

    return "\n\n".join(prompt_lines)


def validate_plan(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    validate_question_field(payload, research_question)
    validate_string_list(payload.get("sub_questions"), "sub_questions", 3, 4)
    return payload


def generate_plan(research_question: str) -> dict:
    return call_model_with_retries(build_planning_prompt, research_question, validate_plan)
