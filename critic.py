import json

from llm_client import call_model_with_retries, validate_string_list
from text_utils import dedupe_strings, first_sentence


CRITIC_TEMPLATE = {
    "critic": {
        "confidence": 7,
        "gaps": [
            "<what the report could not find>",
            "<what still needs verification>",
        ],
        "unverified_claims": [
            "<claim that should be verified>",
            "<another claim that should be verified>",
        ],
    }
}


def build_critic_prompt(
    research_question: str,
    briefing: dict,
    search_results: list[dict],
    retry_feedback: str | None = None,
    previous_response: str | None = None,
) -> str:
    prompt_lines = [
        "You are a research critic focused on trustworthiness.",
        "Return exactly one valid JSON object and nothing else.",
        "Do not include markdown, code fences, commentary, bullet lists, or prose outside the JSON object.",
        "Use double quotes for every JSON key and string value.",
        "Follow this JSON template exactly and keep the same top-level keys:",
        json.dumps(CRITIC_TEMPLATE, indent=2),
        f'Research question: "{research_question}"',
        "Review this synthesized briefing:",
        json.dumps(briefing, indent=2),
        "Use these Tavily search results as the evidence base for your review:",
        json.dumps(search_results, indent=2),
        "Requirements:",
        "1. Return a JSON object with exactly one top-level key: critic.",
        "2. confidence must be an integer from 1 to 10, where 10 means strongly supported by the retrieved evidence.",
        "3. gaps must contain 1 to 4 short strings describing what could not be found or remains uncertain.",
        "4. unverified_claims must contain 1 to 4 short strings naming claims from the briefing that should be checked further.",
        "5. Base the review only on the retrieved evidence and the briefing content.",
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


def validate_critic(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    _ = research_question

    critic = payload.get("critic")
    if not isinstance(critic, dict):
        raise ValueError("critic must be an object")

    confidence = critic.get("confidence")
    if not isinstance(confidence, int) or not 1 <= confidence <= 10:
        raise ValueError("critic.confidence must be an integer from 1 to 10")

    validate_string_list(critic.get("gaps"), "critic.gaps", 1, 4)
    validate_string_list(critic.get("unverified_claims"), "critic.unverified_claims", 1, 4)

    return payload


def normalize_critic_payload(payload: object, briefing: dict, search_results: list[dict]) -> object:
    if not isinstance(payload, dict):
        return payload

    critic = payload.get("critic")
    if not isinstance(critic, dict):
        return payload

    normalized_payload = dict(payload)
    normalized_critic = dict(critic)
    normalized_payload["critic"] = normalized_critic

    confidence = normalized_critic.get("confidence")
    if isinstance(confidence, float) and confidence.is_integer():
        confidence = int(confidence)
    if not isinstance(confidence, int):
        confidence = 5
    normalized_critic["confidence"] = min(10, max(1, confidence))

    gaps = normalized_critic.get("gaps")
    normalized_gaps = []
    if isinstance(gaps, list):
        normalized_gaps = [item.strip() for item in gaps if isinstance(item, str) and item.strip()]

    if not normalized_gaps:
        normalized_gaps.append("The retrieved sources do not fully resolve all sub-questions with high-confidence evidence.")
    normalized_critic["gaps"] = dedupe_strings(normalized_gaps)[:4]

    claims = normalized_critic.get("unverified_claims")
    normalized_claims = []
    if isinstance(claims, list):
        normalized_claims = [item.strip() for item in claims if isinstance(item, str) and item.strip()]

    if not normalized_claims:
        summary = briefing.get("summary")
        if isinstance(summary, str) and summary.strip():
            normalized_claims.append(first_sentence(summary))

    for search_result in search_results[:2]:
        if not isinstance(search_result, dict):
            continue
        answer = search_result.get("answer")
        if isinstance(answer, str) and answer.strip():
            normalized_claims.append(first_sentence(answer))

    if not normalized_claims:
        normalized_claims.append("Some synthesized conclusions should be rechecked against higher-quality sources.")

    normalized_critic["unverified_claims"] = dedupe_strings(normalized_claims)[:4]
    return normalized_payload


def validate_critic_with_context(
    payload: object, research_question: str, briefing: dict, search_results: list[dict]
) -> dict:
    normalized_payload = normalize_critic_payload(payload, briefing, search_results)
    return validate_critic(normalized_payload, research_question)


def critique_briefing_report(research_question: str, briefing: dict, search_results: list[dict]) -> dict:
    model_output = call_model_with_retries(
        lambda question, retry_feedback, previous_response: build_critic_prompt(
            question, briefing, search_results, retry_feedback, previous_response
        ),
        research_question,
        lambda payload, question: validate_critic_with_context(
            payload, question, briefing, search_results
        ),
    )
    return model_output["critic"]


def enrich_saved_output_with_critic(saved_output: dict, research_question: str) -> dict:
    if not isinstance(saved_output, dict):
        return saved_output
    if isinstance(saved_output.get("critic"), dict):
        return saved_output

    research = saved_output.get("research")
    briefing = saved_output.get("briefing")
    if not isinstance(research, dict) or not isinstance(briefing, dict):
        return saved_output

    search_results = research.get("search_results")
    if not isinstance(search_results, list):
        return saved_output

    enriched_output = dict(saved_output)
    enriched_output["critic"] = critique_briefing_report(research_question, briefing, search_results)
    return enriched_output
