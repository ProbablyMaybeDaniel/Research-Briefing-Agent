import json
import sys
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b"
MAX_JSON_RETRIES = 3
PLAN_TEMPLATE = {
    "research_question": "<repeat the user's research question exactly>",
    "sub_questions": [
        "<focused sub-question 1>",
        "<focused sub-question 2>",
        "<focused sub-question 3>",
    ],
}
BRIEFING_TEMPLATE = {
    "research_question": "<repeat the user's research question exactly>",
    "plan": {
        "sub_questions": [
            "<focused sub-question 1>",
            "<focused sub-question 2>",
            "<focused sub-question 3>",
        ]
    },
    "briefing": {
        "summary": "<2-4 sentence synthesis>",
        "key_points": [
            "<key point 1>",
            "<key point 2>",
            "<key point 3>",
        ],
        "open_questions": [
            "<open question 1>",
            "<open question 2>",
        ],
    },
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


def build_briefing_prompt(
    research_question: str,
    sub_questions: list[str],
    retry_feedback: str | None = None,
    previous_response: str | None = None,
) -> str:
    prompt_lines = [
        "You are a research briefing assistant.",
        "Return exactly one valid JSON object and nothing else.",
        "Do not include markdown, code fences, commentary, bullet lists, or prose outside the JSON object.",
        "Use double quotes for every JSON key and string value.",
        "Follow this JSON template exactly and keep the same top-level keys:",
        json.dumps(BRIEFING_TEMPLATE, indent=2),
        f'Research question: "{research_question}"',
        "Use these planned sub-questions as the basis for the briefing:",
        json.dumps(sub_questions, indent=2),
        "Requirements:",
        "1. Set research_question to the user's question exactly.",
        "2. Copy the sub_questions into plan.sub_questions exactly as provided.",
        "3. summary must be a concise 2-4 sentence synthesis across the full plan.",
        "4. key_points must contain 3-5 short strings.",
        "5. open_questions must contain 2-3 short strings.",
        "6. Output valid JSON only.",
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


def extract_json_text(response_text: str) -> str:
    candidate = response_text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        candidate = "\n".join(lines).strip()

    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("response did not contain a JSON object")

    return candidate[start : end + 1]


def validate_string_list(value: object, field_name: str, min_items: int, max_items: int) -> list[str]:
    if not isinstance(value, list) or not min_items <= len(value) <= max_items:
        raise ValueError(f"{field_name} must contain {min_items} to {max_items} items")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{field_name} items must be non-empty strings")
    return value


def validate_question_field(payload: dict, research_question: str) -> None:
    question = payload.get("research_question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("research_question must be a non-empty string")
    if question != research_question:
        raise ValueError("research_question must exactly match the user's question")


def validate_plan(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    validate_question_field(payload, research_question)
    validate_string_list(payload.get("sub_questions"), "sub_questions", 3, 4)
    return payload


def validate_briefing(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    validate_question_field(payload, research_question)

    plan = payload.get("plan")
    if not isinstance(plan, dict):
        raise ValueError("plan must be an object")
    validate_string_list(plan.get("sub_questions"), "plan.sub_questions", 3, 4)

    briefing = payload.get("briefing")
    if not isinstance(briefing, dict):
        raise ValueError("briefing must be an object")

    summary = briefing.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("briefing.summary must be a non-empty string")

    validate_string_list(briefing.get("key_points"), "briefing.key_points", 3, 5)
    validate_string_list(briefing.get("open_questions"), "briefing.open_questions", 2, 3)

    return payload


def validate_briefing_with_plan(
    payload: object, research_question: str, sub_questions: list[str]
) -> dict:
    validated_payload = validate_briefing(payload, research_question)
    plan_sub_questions = validated_payload["plan"]["sub_questions"]
    if plan_sub_questions != sub_questions:
        raise ValueError("plan.sub_questions must exactly match the generated plan")

    return validated_payload


def parse_model_json(
    response_text: str, research_question: str, validator
) -> dict:
    json_text = extract_json_text(response_text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc

    return validator(payload, research_question)


def call_model_with_retries(prompt_builder, research_question: str, validator) -> dict:
    retry_feedback = None
    previous_response = None

    for _ in range(MAX_JSON_RETRIES):
        payload = {
            "model": MODEL_NAME,
            "prompt": prompt_builder(research_question, retry_feedback, previous_response),
            "stream": False,
        }
        request = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to reach Ollama at {OLLAMA_URL}: {exc}") from exc

        raw_response = body.get("response", "")

        try:
            return parse_model_json(raw_response, research_question, validator)
        except ValueError as exc:
            retry_feedback = str(exc)
            previous_response = raw_response

    raise RuntimeError(
        "Model did not return valid JSON after "
        f"{MAX_JSON_RETRIES} attempts. Last validation error: {retry_feedback}"
    )


def generate_plan(research_question: str) -> dict:
    return call_model_with_retries(build_planning_prompt, research_question, validate_plan)


def generate_briefing(research_question: str) -> dict:
    plan = generate_plan(research_question)
    sub_questions = plan["sub_questions"]
    return call_model_with_retries(
        lambda question, retry_feedback, previous_response: build_briefing_prompt(
            question, sub_questions, retry_feedback, previous_response
        ),
        research_question,
        lambda payload, question: validate_briefing_with_plan(
            payload, question, sub_questions
        ),
    )


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python main.py \"your research question\"", file=sys.stderr)
        return 1

    research_question = " ".join(sys.argv[1:]).strip()
    if not research_question:
        print("Research question cannot be empty.", file=sys.stderr)
        return 1

    try:
        briefing = generate_briefing(research_question)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(json.dumps(briefing, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())