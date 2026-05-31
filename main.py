import json
import sys
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b"
MAX_JSON_RETRIES = 3
JSON_TEMPLATE = {
    "research_question": "<repeat the user's research question exactly>",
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


def build_prompt(
    research_question: str,
    retry_feedback: str | None = None,
    previous_response: str | None = None,
) -> str:
    prompt_lines = [
        "You are a research briefing assistant.",
        "Return exactly one valid JSON object and nothing else.",
        "Do not include markdown, code fences, commentary, bullet lists, or prose outside the JSON object.",
        "Use double quotes for every JSON key and string value.",
        "Follow this JSON template exactly and keep the same top-level keys:",
        json.dumps(JSON_TEMPLATE, indent=2),
        f'Research question: "{research_question}"',
        "Requirements:",
        "1. Set research_question to the user's question exactly.",
        "2. summary must be a concise 2-4 sentence synthesis.",
        "3. key_points must contain 3-5 short strings.",
        "4. open_questions must contain 2-3 short strings.",
        "5. Output valid JSON only.",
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


def validate_briefing(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    question = payload.get("research_question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("research_question must be a non-empty string")
    if question != research_question:
        raise ValueError("research_question must exactly match the user's question")

    briefing = payload.get("briefing")
    if not isinstance(briefing, dict):
        raise ValueError("briefing must be an object")

    summary = briefing.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("briefing.summary must be a non-empty string")

    key_points = briefing.get("key_points")
    if not isinstance(key_points, list) or not 3 <= len(key_points) <= 5:
        raise ValueError("briefing.key_points must contain 3 to 5 items")
    if not all(isinstance(item, str) and item.strip() for item in key_points):
        raise ValueError("briefing.key_points items must be non-empty strings")

    open_questions = briefing.get("open_questions")
    if not isinstance(open_questions, list) or not 2 <= len(open_questions) <= 3:
        raise ValueError("briefing.open_questions must contain 2 to 3 items")
    if not all(isinstance(item, str) and item.strip() for item in open_questions):
        raise ValueError("briefing.open_questions items must be non-empty strings")

    return payload


def parse_briefing_response(response_text: str, research_question: str) -> dict:
    json_text = extract_json_text(response_text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc

    return validate_briefing(payload, research_question)


def generate_briefing(research_question: str) -> dict:
    retry_feedback = None
    previous_response = None

    for _ in range(MAX_JSON_RETRIES):
        payload = {
            "model": MODEL_NAME,
            "prompt": build_prompt(research_question, retry_feedback, previous_response),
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
            return parse_briefing_response(raw_response, research_question)
        except ValueError as exc:
            retry_feedback = str(exc)
            previous_response = raw_response

    raise RuntimeError(
        "Model did not return valid briefing JSON after "
        f"{MAX_JSON_RETRIES} attempts. Last validation error: {retry_feedback}"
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