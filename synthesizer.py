import json

from llm_client import call_model_with_retries, validate_string_list
from text_utils import dedupe_strings, first_sentence


BRIEFING_TEMPLATE = {
    "briefing": {
        "title": "<briefing title>",
        "summary": "<2-4 sentence synthesis>",
        "sections": [
            {
                "sub_question": "<focused sub-question 1>",
                "insight": "<2-3 sentence synthesis for this sub-question>",
            }
        ],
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


def build_briefing_prompt(
    research_question: str,
    sub_questions: list[str],
    search_results: list[dict],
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
        "Use the retrieved Tavily search results below as the evidence base for your synthesis:",
        json.dumps(search_results, indent=2),
        "Requirements:",
        "1. Return a JSON object with exactly one top-level key: briefing.",
        "2. title must be a concise report title.",
        "3. summary must be a concise 2-4 sentence synthesis across the full plan.",
        "4. sections must contain one entry for each sub-question in the same order.",
        "5. Each section must copy the matching sub_question exactly and provide a short evidence-grounded insight.",
        "6. key_points must contain exactly 3 short strings.",
        "7. open_questions must contain exactly 2 short strings.",
        "8. Ground the briefing in the retrieved evidence and do not invent sources.",
        "9. Do not repeat the raw search results in the output.",
        "10. Output valid JSON only.",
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


def validate_briefing(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    _ = research_question

    briefing = payload.get("briefing")
    if not isinstance(briefing, dict):
        raise ValueError("briefing must be an object")

    title = briefing.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("briefing.title must be a non-empty string")

    summary = briefing.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("briefing.summary must be a non-empty string")

    sections = briefing.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("briefing.sections must be a non-empty array")

    for section in sections:
        if not isinstance(section, dict):
            raise ValueError("each briefing.sections entry must be an object")

        sub_question = section.get("sub_question")
        insight = section.get("insight")
        if not isinstance(sub_question, str) or not sub_question.strip():
            raise ValueError("each briefing.sections sub_question must be a non-empty string")
        if not isinstance(insight, str) or not insight.strip():
            raise ValueError("each briefing.sections insight must be a non-empty string")

    validate_string_list(briefing.get("key_points"), "briefing.key_points", 3, 5)
    validate_string_list(briefing.get("open_questions"), "briefing.open_questions", 2, 3)

    return payload


def build_section_insight(search_result: dict) -> str:
    answer = search_result.get("answer")
    if isinstance(answer, str) and answer.strip():
        return " ".join(answer.strip().split())

    results = search_result.get("results")
    if isinstance(results, list):
        snippets = []
        for result in results[:2]:
            if not isinstance(result, dict):
                continue
            content = result.get("content")
            if isinstance(content, str) and content.strip():
                snippets.append(first_sentence(content))
        insight = ". ".join(snippet for snippet in snippets if snippet)
        if insight:
            return insight + "."

    return "Retrieved evidence was limited, but the available sources still indicate this is a relevant line of inquiry."


def normalize_briefing_payload(payload: object, sub_questions: list[str], search_results: list[dict]) -> object:
    if not isinstance(payload, dict):
        return payload

    briefing = payload.get("briefing")
    if not isinstance(briefing, dict):
        return payload

    normalized_payload = dict(payload)
    normalized_briefing = dict(briefing)
    normalized_payload["briefing"] = normalized_briefing

    section_lookup: dict[str, str] = {}
    sections = normalized_briefing.get("sections")
    if isinstance(sections, list):
        for section in sections:
            if not isinstance(section, dict):
                continue
            sub_question = section.get("sub_question")
            insight = section.get("insight")
            if isinstance(sub_question, str) and isinstance(insight, str):
                normalized_sub_question = sub_question.strip()
                normalized_insight = " ".join(insight.strip().split())
                if normalized_sub_question and normalized_insight:
                    section_lookup[normalized_sub_question] = normalized_insight

    search_result_lookup = {
        search_result.get("sub_question"): search_result
        for search_result in search_results
        if isinstance(search_result, dict) and isinstance(search_result.get("sub_question"), str)
    }

    normalized_sections = []
    for sub_question in sub_questions:
        insight = section_lookup.get(sub_question)
        if not insight:
            search_result = search_result_lookup.get(sub_question, {})
            if isinstance(search_result, dict):
                insight = build_section_insight(search_result)
        normalized_sections.append({"sub_question": sub_question, "insight": insight})

    normalized_briefing["sections"] = normalized_sections

    key_points = normalized_briefing.get("key_points")
    normalized_key_points = []
    if isinstance(key_points, list):
        normalized_key_points = [item.strip() for item in key_points if isinstance(item, str) and item.strip()]

    for section in normalized_sections:
        insight = section.get("insight")
        if isinstance(insight, str) and insight.strip():
            normalized_key_points.append(first_sentence(insight))

    for search_result in search_results:
        answer = search_result.get("answer")
        if isinstance(answer, str) and answer.strip():
            normalized_key_points.append(first_sentence(answer))

    normalized_briefing["key_points"] = dedupe_strings(normalized_key_points)[:5]

    open_questions = normalized_briefing.get("open_questions")
    normalized_open_questions = []
    if isinstance(open_questions, list):
        normalized_open_questions = [
            item.strip() for item in open_questions if isinstance(item, str) and item.strip()
        ]

    normalized_open_questions.extend(sub_question.strip() for sub_question in sub_questions if sub_question.strip())
    normalized_briefing["open_questions"] = dedupe_strings(normalized_open_questions)[:3]

    return normalized_payload


def validate_briefing_with_plan(
    payload: object,
    research_question: str,
    sub_questions: list[str],
    search_results: list[dict],
) -> dict:
    normalized_payload = normalize_briefing_payload(payload, sub_questions, search_results)
    validated_payload = validate_briefing(normalized_payload, research_question)
    sections = validated_payload["briefing"]["sections"]
    if len(sections) != len(sub_questions):
        raise ValueError("briefing.sections must contain one entry for each generated sub-question")

    section_questions = [section["sub_question"] for section in sections]
    if section_questions != sub_questions:
        raise ValueError("briefing.sections sub_question values must exactly match the generated plan")

    return validated_payload


def synthesize_briefing_report(research_question: str, sub_questions: list[str], search_results: list[dict]) -> dict:
    model_output = call_model_with_retries(
        lambda question, retry_feedback, previous_response: build_briefing_prompt(
            question, sub_questions, search_results, retry_feedback, previous_response
        ),
        research_question,
        lambda payload, question: validate_briefing_with_plan(
            payload, question, sub_questions, search_results
        ),
    )
    return model_output["briefing"]
