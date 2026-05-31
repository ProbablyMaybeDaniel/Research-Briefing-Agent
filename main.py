import json
import os
import sys
from datetime import datetime, timezone
import urllib.error
import urllib.request


OLLAMA_URL = "http://localhost:11434/api/generate"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MODEL_NAME = "gemma3:4b"
TAVILY_API_KEY_ENV_VAR = "TAVILY_API_KEY"
DOTENV_PATH = ".env"
SESSIONS_PATH = "sessions.json"
MAX_JSON_RETRIES = 3
TAVILY_MAX_RESULTS = 3
PLAN_TEMPLATE = {
    "research_question": "<repeat the user's research question exactly>",
    "sub_questions": [
        "<focused sub-question 1>",
        "<focused sub-question 2>",
        "<focused sub-question 3>",
    ],
}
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


def load_dotenv_file(file_path: str = DOTENV_PATH) -> None:
    if not os.path.exists(file_path):
        return

    with open(file_path, "r", encoding="utf-8") as dotenv_file:
        for raw_line in dotenv_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def normalize_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


def load_sessions(file_path: str = SESSIONS_PATH) -> list[dict]:
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as sessions_file:
        try:
            sessions = json.load(sessions_file)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{file_path} contains invalid JSON: {exc.msg}") from exc

    if not isinstance(sessions, list):
        raise RuntimeError(f"{file_path} must contain a JSON array of saved sessions")

    normalized_sessions = []
    for session in sessions:
        if not isinstance(session, dict):
            continue
        normalized_sessions.append(session)

    return normalized_sessions


def save_sessions(sessions: list[dict], file_path: str = SESSIONS_PATH) -> None:
    with open(file_path, "w", encoding="utf-8") as sessions_file:
        json.dump(sessions, sessions_file, indent=2)
        sessions_file.write("\n")


def find_saved_session(sessions: list[dict], research_question: str) -> dict | None:
    normalized_question = normalize_question(research_question)
    for session in reversed(sessions):
        if not isinstance(session, dict):
            continue
        session_question = session.get("question")
        session_output = session.get("output")
        if not isinstance(session_question, str) or not isinstance(session_output, dict):
            continue
        if normalize_question(session_question) == normalized_question:
            return session_output

    return None


def save_session_output(sessions: list[dict], research_question: str, output: dict) -> None:
    sessions.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": research_question,
            "output": output,
        }
    )
    save_sessions(sessions)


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


def validate_search_results(search_results: object, expected_sub_questions: list[str]) -> list[dict]:
    if not isinstance(search_results, list) or len(search_results) != len(expected_sub_questions):
        raise ValueError("research.search_results must contain one entry for each generated sub-question")

    normalized_results: list[dict] = []
    for expected_sub_question, search_result in zip(expected_sub_questions, search_results):
        if not isinstance(search_result, dict):
            raise ValueError("each research.search_results entry must be an object")

        sub_question = search_result.get("sub_question")
        if sub_question != expected_sub_question:
            raise ValueError("research.search_results sub_question values must exactly match the generated plan")

        query = search_result.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("research.search_results query must be a non-empty string")

        results = search_result.get("results")
        if not isinstance(results, list):
            raise ValueError("research.search_results results must be an array")

        normalized_source_results = []
        for source in results:
            if not isinstance(source, dict):
                raise ValueError("each Tavily result must be an object")

            title = source.get("title")
            url = source.get("url")
            content = source.get("content")

            if not isinstance(title, str) or not title.strip():
                raise ValueError("each Tavily result title must be a non-empty string")
            if not isinstance(url, str) or not url.strip():
                raise ValueError("each Tavily result url must be a non-empty string")
            if not isinstance(content, str):
                raise ValueError("each Tavily result content must be a string")

            normalized_source: dict[str, object] = {
                "title": title,
                "url": url,
                "content": content,
            }

            score = source.get("score")
            if score is not None:
                if not isinstance(score, (int, float)):
                    raise ValueError("each Tavily result score must be numeric when present")
                normalized_source["score"] = float(score)

            normalized_source_results.append(normalized_source)

        normalized_search_result = {
            "sub_question": sub_question,
            "query": query,
            "results": normalized_source_results,
        }

        answer = search_result.get("answer")
        if answer is not None:
            if not isinstance(answer, str):
                raise ValueError("research.search_results answer must be a string when present")
            normalized_search_result["answer"] = answer

        normalized_results.append(normalized_search_result)

    return normalized_results


def validate_plan(payload: object, research_question: str) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("top-level JSON value must be an object")

    validate_question_field(payload, research_question)
    validate_string_list(payload.get("sub_questions"), "sub_questions", 3, 4)
    return payload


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


def dedupe_strings(values: list[str]) -> list[str]:
    unique_values: list[str] = []
    seen_values: set[str] = set()
    for value in values:
        normalized_value = value.strip()
        if not normalized_value:
            continue
        lowercase_value = normalized_value.lower()
        if lowercase_value in seen_values:
            continue
        seen_values.add(lowercase_value)
        unique_values.append(normalized_value)
    return unique_values


def first_sentence(text: str) -> str:
    normalized_text = " ".join(text.strip().split())
    if not normalized_text:
        return ""

    for separator in (". ", "? ", "! "):
        if separator in normalized_text:
            return normalized_text.split(separator, 1)[0].strip().rstrip(".?!")

    return normalized_text.rstrip(".?!")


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


def normalize_briefing_payload(
    payload: object, sub_questions: list[str], search_results: list[dict]
) -> object:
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

    if isinstance(normalized_sections, list):
        for section in normalized_sections:
            if not isinstance(section, dict):
                continue
            insight = section.get("insight")
            if isinstance(insight, str) and insight.strip():
                normalized_key_points.append(first_sentence(insight))

    for search_result in search_results:
        if not isinstance(search_result, dict):
            continue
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


def validate_critic_with_context(
    payload: object, research_question: str, briefing: dict, search_results: list[dict]
) -> dict:
    normalized_payload = normalize_critic_payload(payload, briefing, search_results)
    return validate_critic(normalized_payload, research_question)


def parse_model_json(
    response_text: str, research_question: str, validator
) -> dict:
    json_text = extract_json_text(response_text)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc

    return validator(payload, research_question)


def post_json(
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
    service_name: str,
) -> dict:
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{service_name} returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach {service_name}: {exc}") from exc

    try:
        parsed_body = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{service_name} returned invalid JSON: {exc.msg}") from exc

    if not isinstance(parsed_body, dict):
        raise RuntimeError(f"{service_name} returned a non-object JSON payload")

    return parsed_body


def get_tavily_api_key() -> str:
    api_key = os.environ.get(TAVILY_API_KEY_ENV_VAR, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Set the {TAVILY_API_KEY_ENV_VAR} environment variable before running Tavily search."
        )
    return api_key


def normalize_tavily_search_response(sub_question: str, response_body: dict) -> dict:
    query = response_body.get("query")
    normalized_query = query if isinstance(query, str) and query.strip() else sub_question

    raw_results = response_body.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("Tavily returned an invalid results payload")

    normalized_results = []
    for raw_result in raw_results[:TAVILY_MAX_RESULTS]:
        if not isinstance(raw_result, dict):
            continue

        title = raw_result.get("title")
        url = raw_result.get("url")
        content = raw_result.get("content")
        if not isinstance(title, str) or not title.strip():
            continue
        if not isinstance(url, str) or not url.strip():
            continue
        if not isinstance(content, str):
            content = ""

        normalized_result: dict[str, object] = {
            "title": title.strip(),
            "url": url.strip(),
            "content": content.strip(),
        }

        score = raw_result.get("score")
        if isinstance(score, (int, float)):
            normalized_result["score"] = round(float(score), 4)

        normalized_results.append(normalized_result)

    normalized_search_result = {
        "sub_question": sub_question,
        "query": normalized_query,
        "results": normalized_results,
    }

    answer = response_body.get("answer")
    if isinstance(answer, str) and answer.strip():
        normalized_search_result["answer"] = answer.strip()

    return normalized_search_result


def search_sub_question(sub_question: str, tavily_api_key: str) -> dict:
    payload = {
        "query": sub_question,
        "topic": "general",
        "search_depth": "basic",
        "max_results": TAVILY_MAX_RESULTS,
        "include_answer": "basic",
        "include_usage": True,
    }
    response_body = post_json(
        TAVILY_SEARCH_URL,
        payload,
        headers={"Authorization": f"Bearer {tavily_api_key}"},
        timeout=60,
        service_name="Tavily",
    )
    return normalize_tavily_search_response(sub_question, response_body)


def search_sub_questions(sub_questions: list[str]) -> list[dict]:
    tavily_api_key = get_tavily_api_key()
    search_results = [search_sub_question(sub_question, tavily_api_key) for sub_question in sub_questions]
    return validate_search_results(search_results, sub_questions)


def call_model_with_retries(prompt_builder, research_question: str, validator) -> dict:
    retry_feedback = None
    previous_response = None

    for _ in range(MAX_JSON_RETRIES):
        request_payload = {
            "model": MODEL_NAME,
            "prompt": prompt_builder(research_question, retry_feedback, previous_response),
            "stream": False,
        }
        body = post_json(
            OLLAMA_URL,
            request_payload,
            timeout=120,
            service_name=f"Ollama at {OLLAMA_URL}",
        )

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


def synthesize_briefing_report(
    research_question: str, sub_questions: list[str], search_results: list[dict]
) -> dict:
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


def critique_briefing_report(
    research_question: str, briefing: dict, search_results: list[dict]
) -> dict:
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


def main() -> int:
    load_dotenv_file()

    if len(sys.argv) < 2:
        print("Usage: python main.py \"your research question\"", file=sys.stderr)
        return 1

    research_question = " ".join(sys.argv[1:]).strip()
    if not research_question:
        print("Research question cannot be empty.", file=sys.stderr)
        return 1

    try:
        sessions = load_sessions()
        briefing = find_saved_session(sessions, research_question)
        if briefing is None:
            briefing = run_research_pipeline(research_question)
        else:
            briefing = enrich_saved_output_with_critic(briefing, research_question)
        save_session_output(sessions, research_question, briefing)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    print(json.dumps(briefing, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())